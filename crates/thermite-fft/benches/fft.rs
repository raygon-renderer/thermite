//! Complex FFT benchmarks, against RustFFT and between internal variants.
//!
//! The founding comparisons:
//!
//! 1. **vs RustFFT, batched.** Both compute exactly `LANES` independent transforms of
//!    size N per iteration. We do them in parallel across lanes, RustFFT does them
//!    serially (its `process` over a buffer of `LANES * N` chops it into `LANES`
//!    chunks). Identical work, and the outputs are checked to agree in
//!    `tests/batched.rs::agrees_with_rustfft`.
//! 2. **The layout tax**, measured rather than assumed. Our kernel wants lane-major data,
//!    RustFFT takes the AoS layout its callers already have. `marshal-only` and
//!    `thermite-fft+marshal` price that difference explicitly, because burying it outside
//!    the timed loop would flatter us for a cost a drop-in user actually pays.
//! 3. **radix-4 vs radix-8** schedules, internally, at one length.

mod nd;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};

use std::hint::black_box;

use thermite_complex::Complex as TComplex;
use thermite_complex::prelude::ComplexVector;

use thermite_fft::internals::algorithm::stockham::{schedule_radix4, schedule_radix8};
use thermite_fft::internals::interleaved::{
    CodeletTwiddles, build_twiddles, build_twiddles16, build_twiddles32, build_twiddles64, codelet, codelet16,
    codelet32, codelet64, half_root2, rotation_mask,
};
use thermite_fft::internals::plan::{Node, plan_of, root_of, root_of_mut};
use thermite_fft::internals::twiddles;
use thermite_fft::{AlignedComplex, CompactFft, Direction, FftPolicy, FftReal, LaneMajor, Plan, Planner};

/// A lane-major buffer of `groups` groups for `plan`, transform `t` filled with the test tone
/// `value(t * len + i)`.
fn filled<E: FftReal, P: FftPolicy>(
    plan: &Plan<E, P>,
    buf: LaneMajor<E>,
    value: impl Fn(usize) -> TComplex<E>,
) -> LaneMajor<E> {
    let mut buf = buf;
    let n = plan.len();
    for t in 0..buf.transforms() {
        let s: Vec<TComplex<E>> = (0..n).map(|i| value(t * n + i)).collect();
        buf.pack_signal(t, &s);
    }
    buf
}

use thermite::backend::x86_v3::X86V3;
use thermite::prelude::{GenericVector, Vector};
use thermite::simd::Simd;

use rustfft::FftPlanner;
use rustfft::num_complex::Complex32;

/// The interleaved codelet at the machine's native AVX2 width, timed against RustFFT single.
///
/// One transform of one AoS signal, in place, no marshalling. The same "fast, period" contest as
/// `bench_single_vs_rustfft`, but on the interleaved codelet for the small sizes it targets.
type IV = Vector<<X86V3 as Simd>::f32x8>;

#[target_feature(enable = "avx2,fma")]
unsafe fn run_codelet<const N: usize>(scalars: &mut [f32], tw: &CodeletTwiddles<IV>) {
    codelet::<IV, N>(scalars, tw);
}

#[target_feature(enable = "avx2,fma")]
unsafe fn run_codelet16(scalars: &mut [f32], tw_r: &[IV; 4], tw_i: &[IV; 4], rot: IV) {
    codelet16::<IV>(scalars, tw_r, tw_i, rot);
}

/// The N=16 flat radix-2 codelet vs the 4x4 six-step `codelet16`, vs RustFFT.
fn bench_codelet16(c: &mut Criterion) {
    let mut group = c.benchmark_group("codelet16_f32");
    group.throughput(Throughput::Elements(16));

    let mut scalars: Vec<f32> = (0..32).map(|i| (i as f32 * 0.1).sin()).collect();

    let tw_flat = build_twiddles::<IV>(16, Direction::Forward);
    group.bench_function("flat-radix2", |b| {
        b.iter(|| unsafe { run_codelet::<16>(black_box(&mut scalars), black_box(&tw_flat)) });
    });

    let (tw_r, tw_i) = build_twiddles16::<IV>(Direction::Forward);
    let rot = rotation_mask::<IV>(Direction::Forward);
    group.bench_function("sixstep-4x4", |b| {
        b.iter(|| unsafe {
            run_codelet16(
                black_box(&mut scalars),
                black_box(&tw_r),
                black_box(&tw_i),
                black_box(rot),
            )
        });
    });

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(16);
    let mut buf: Vec<Complex32> = (0..16).map(|i| Complex32::new((i as f32 * 0.1).sin(), 0.0)).collect();
    let mut scratch = vec![Complex32::new(0.0, 0.0); fft.get_inplace_scratch_len()];
    group.bench_function("rustfft", |b| {
        b.iter(|| fft.process_with_scratch(black_box(&mut buf), black_box(&mut scratch)));
    });

    group.finish();
}

#[target_feature(enable = "avx2,fma")]
unsafe fn run_codelet32(scalars: &mut [f32], tw_r: &[IV; 6], tw_i: &[IV; 6], rot: IV, hr2: IV) {
    codelet32::<IV>(scalars, tw_r, tw_i, rot, hr2);
}

/// The N=32 flat radix-2 codelet (slow scatter store, R>C) vs the 4x8 mixed-radix
/// `codelet32`, vs RustFFT.
fn bench_codelet32(c: &mut Criterion) {
    let mut group = c.benchmark_group("codelet32_f32");
    group.throughput(Throughput::Elements(32));

    let mut scalars: Vec<f32> = (0..64).map(|i| (i as f32 * 0.1).sin()).collect();

    let tw_flat = build_twiddles::<IV>(32, Direction::Forward);
    group.bench_function("flat-radix2", |b| {
        b.iter(|| unsafe { run_codelet::<32>(black_box(&mut scalars), black_box(&tw_flat)) });
    });

    let (tw_r, tw_i) = build_twiddles32::<IV>(Direction::Forward);
    let rot = rotation_mask::<IV>(Direction::Forward);
    let hr2 = half_root2::<IV>();
    group.bench_function("mixedradix-4x8", |b| {
        b.iter(|| unsafe {
            run_codelet32(
                black_box(&mut scalars),
                black_box(&tw_r),
                black_box(&tw_i),
                black_box(rot),
                black_box(hr2),
            )
        });
    });

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(32);
    let mut buf: Vec<Complex32> = (0..32).map(|i| Complex32::new((i as f32 * 0.1).sin(), 0.0)).collect();
    let mut scratch = vec![Complex32::new(0.0, 0.0); fft.get_inplace_scratch_len()];
    group.bench_function("rustfft", |b| {
        b.iter(|| fft.process_with_scratch(black_box(&mut buf), black_box(&mut scratch)));
    });

    group.finish();
}

#[target_feature(enable = "avx2,fma")]
unsafe fn run_codelet64(scalars: &mut [f32], tw_r: &[IV; 14], tw_i: &[IV; 14], rot: IV, hr2: IV) {
    codelet64::<IV>(scalars, tw_r, tw_i, rot, hr2);
}

/// N=64 flat radix-2 (worst flat size) vs the 8x8 mixed-radix `codelet64`, vs RustFFT.
fn bench_codelet64(c: &mut Criterion) {
    let mut group = c.benchmark_group("codelet64_f32");
    group.throughput(Throughput::Elements(64));

    let mut scalars: Vec<f32> = (0..128).map(|i| (i as f32 * 0.1).sin()).collect();

    let tw_flat = build_twiddles::<IV>(64, Direction::Forward);
    group.bench_function("flat-radix2", |b| {
        b.iter(|| unsafe { run_codelet::<64>(black_box(&mut scalars), black_box(&tw_flat)) });
    });

    let (tw_r, tw_i) = build_twiddles64::<IV>(Direction::Forward);
    let rot = rotation_mask::<IV>(Direction::Forward);
    let hr2 = half_root2::<IV>();
    group.bench_function("mixedradix-8x8", |b| {
        b.iter(|| unsafe {
            run_codelet64(
                black_box(&mut scalars),
                black_box(&tw_r),
                black_box(&tw_i),
                black_box(rot),
                black_box(hr2),
            )
        });
    });

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(64);
    let mut buf: Vec<Complex32> = (0..64).map(|i| Complex32::new((i as f32 * 0.1).sin(), 0.0)).collect();
    let mut scratch = vec![Complex32::new(0.0, 0.0); fft.get_inplace_scratch_len()];
    group.bench_function("rustfft", |b| {
        b.iter(|| fft.process_with_scratch(black_box(&mut buf), black_box(&mut scratch)));
    });

    group.finish();
}

fn bench_interleaved(c: &mut Criterion) {
    let mut group = c.benchmark_group("interleaved_f32");

    macro_rules! one {
        ($n:literal) => {{
            let n: usize = $n;
            group.throughput(Throughput::Elements(n as u64));

            let mut scalars: Vec<f32> = (0..2 * n).map(|i| (i as f32 * 0.1).sin()).collect();
            let tw = build_twiddles::<IV>(n, Direction::Forward);

            group.bench_with_input(BenchmarkId::new("thermite-interleaved", n), &n, |b, _| {
                // Safety: bench host is AVX2 (the whole suite runs on x86_v3).
                b.iter(|| unsafe { run_codelet::<$n>(black_box(&mut scalars), black_box(&tw)) });
            });

            let mut planner = FftPlanner::<f32>::new();
            let fft = planner.plan_fft_forward(n);
            let mut buf: Vec<Complex32> = (0..n).map(|i| Complex32::new((i as f32 * 0.1).sin(), 0.0)).collect();
            let mut scratch = vec![Complex32::new(0.0, 0.0); fft.get_inplace_scratch_len()];
            group.bench_with_input(BenchmarkId::new("rustfft", n), &n, |b, _| {
                b.iter(|| fft.process_with_scratch(black_box(&mut buf), black_box(&mut scratch)));
            });
        }};
    }

    one!(8);
    one!(16);
    one!(32);
    one!(64);

    group.finish();
}

const SIZES: [usize; 5] = [64, 256, 1024, 4096, 16384];

/// Our batched mode against RustFFT running the same number of transforms serially.
///
/// **What is identical:** both contenders compute `LANES` (= 8 on AVX2) independent
/// forward complex f32 FFTs of size N, unnormalized, in natural output order, per
/// iteration. RustFFT's `process` over a `LANES * N` buffer chops it into `LANES` chunks
/// and transforms each. The outputs are checked to agree bin-for-bin by
/// `tests/batched.rs::agrees_with_rustfft`. The ratios below are meaningless without
/// that.
///
/// **What differs, and is therefore measured three ways:**
///
/// * `thermite-fft`: our kernel on lane-major data. This is the honest number _if your
///   data is already lane-major_, which is the mode the crate exists for.
/// * `thermite-fft+marshal`: the same, plus `LaneMajor::pack` and `unpack`. This is
///   the honest number for a **drop-in** RustFFT replacement: the caller hands us `LANES`
///   ordinary AoS signals and wants them back. The marshalling is scalar, so this is a
///   pessimistic bound ([`Plan::execute_batched_aos`] fuses the layout change instead).
/// * `rustfft`: AoS in, AoS out. No marshalling exists for it to pay.
///
/// * `marshal-only`: `pack` + `unpack` with **no transform at all**, so the
///   layout tax is a number on the page rather than a hand-wave.
///
/// All contenders re-transform a warm in-place buffer (`b.iter`), which is what RustFFT's
/// own benches do. Repeated in-place FFTs grow their values without bound, but that costs
/// nothing on x86 (no denormal path is entered, since the values go up, and inf/NaN run at
/// full speed), and both sides are treated identically. Feeding fresh input per iteration
/// via `iter_batched` is _worse_: our buffer clone goes through `alloc_zeroed`, so every
/// iteration first-touches fresh OS pages and the page faults land inside the timed
/// region, measuring the allocator instead of the FFT.
fn bench_vs_rustfft(c: &mut Criterion) {
    let lanes = Planner::<f32>::new().lanes();

    let mut group = c.benchmark_group("batched_f32");

    for n in SIZES {
        // Each iteration computes `lanes` transforms of size `n`, in every contender.
        group.throughput(Throughput::Elements((n * lanes) as u64));

        let signals: Vec<Vec<TComplex<f32>>> = (0..lanes)
            .map(|l| {
                (0..n)
                    .map(|i| TComplex::new((i as f32 * 0.1 + l as f32).sin(), (i as f32 * 0.3).cos()))
                    .collect()
            })
            .collect();

        let views: Vec<&[TComplex<f32>]> = signals.iter().map(Vec::as_slice).collect();

        // --- thermite-fft, lane-major data (no marshalling) ---
        let plan = Planner::<f32>::new().plan_forward(n);

        let mut packed = plan.make_buffer(1);
        packed.pack(&views);

        let mut scratch = plan.make_scratch();

        group.bench_with_input(BenchmarkId::new("thermite-fft", n), &n, |b, _| {
            b.iter(|| plan.execute_batched(black_box(&mut packed), black_box(&mut scratch)));
        });

        // --- the layout tax, alone: pack + unpack, no transform ---
        let mut marshal_buf = plan.make_buffer(1);
        let mut marshal_out = vec![TComplex::new(0.0f32, 0.0); n];

        group.bench_with_input(BenchmarkId::new("marshal-only", n), &n, |b, _| {
            b.iter(|| {
                black_box(&mut marshal_buf).pack(black_box(&views));

                for lane in 0..lanes {
                    black_box(&marshal_buf).unpack(lane, black_box(&mut marshal_out));
                }
            });
        });

        // --- thermite-fft, drop-in: AoS in, transform, AoS out ---
        let mut dropin_scratch = plan.make_scratch();

        group.bench_with_input(BenchmarkId::new("thermite-fft+marshal", n), &n, |b, _| {
            b.iter(|| {
                black_box(&mut marshal_buf).pack(black_box(&views));
                plan.execute_batched(black_box(&mut marshal_buf), black_box(&mut dropin_scratch));

                for lane in 0..lanes {
                    black_box(&marshal_buf).unpack(lane, black_box(&mut marshal_out));
                }
            });
        });

        // --- rustfft ---
        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(n);

        let mut buffer: Vec<Complex32> = signals.iter().flatten().map(|z| Complex32::new(z.re, z.im)).collect();

        let mut rf_scratch = vec![Complex32::new(0.0, 0.0); fft.get_inplace_scratch_len()];

        group.bench_with_input(BenchmarkId::new("rustfft", n), &n, |b, _| {
            b.iter(|| {
                // buffer.len() == lanes * n, so this runs exactly `lanes` transforms.
                fft.process_with_scratch(black_box(&mut buffer), black_box(&mut rf_scratch));
            });
        });
    }

    group.finish();
}

/// What radix-4 bought over radix-2, in isolation: same driver, same data, same element
/// type, through the same dispatched entry point at native width. Only the schedule
/// differs.
///
/// It has to go through `execute_batched` (not the raw driver at
/// `Complex<Vector<f32>>`, which is the *1-lane scalar* vector and is compiled outside
/// any `target_feature` context) or it measures scalar codegen and says nothing about
/// the SIMD kernel.
fn bench_radix(c: &mut Criterion) {
    let lanes = Planner::<f32>::new().lanes();

    let mut group = c.benchmark_group("radix_f32");

    // Radix-4 vs radix-8 schedules, same run, from L1-resident sizes to past L2.
    let sizes = [64usize, 256, 1024, 4096, 16384, 65536, 512, 2048];

    for n in sizes {
        group.throughput(Throughput::Elements((n * lanes) as u64));

        for (label, schedule) in [("radix4", schedule_radix4(n)), ("radix8", schedule_radix8(n))] {
            // Plans built by hand so the two differ only in their schedule.
            let root = Node::Stockham {
                len: n,
                twiddles: twiddles::build_stockham::<f32>(n, &schedule, Direction::Forward),
                schedule: schedule.into_boxed_slice(),
                two_level: None,
                two_pass: None,
                small: None,
            };
            // SAFETY: the tables are built for this length and schedule.
            let plan: Plan<f32> = unsafe { plan_of(root, Direction::Forward) };

            let mut data = filled(&plan, plan.make_buffer(1), |i| TComplex::new((i as f32 * 0.1).sin(), (i as f32 * 0.3).cos()));
            let mut scratch = plan.make_scratch();

            group.bench_with_input(BenchmarkId::new(label, n), &n, |b, _| {
                b.iter(|| plan.execute_batched(black_box(&mut data), black_box(&mut scratch)));
            });
        }
    }

    group.finish();
}

/// **The "fast, period" comparison.** One transform of one AoS signal, both libraries
/// taking and returning the caller's ordinary `[Complex<f32>]`, no marshalling on either
/// side, because the single-transform path has none: the drop-in case.
fn bench_single_vs_rustfft(c: &mut Criterion) {
    let mut group = c.benchmark_group("single_f32");

    // 8/16/32 exercise the interleaved codelet (sub-LANES^2), 64+ the planar prologue, except 64,
    // which the codelet also handles. All go through the public `plan_single`/`execute` API.
    for n in [8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 16384] {
        group.throughput(Throughput::Elements(n as u64));

        let signal: Vec<TComplex<f32>> = (0..n)
            .map(|i| TComplex::new((i as f32 * 0.1).sin(), (i as f32 * 0.3).cos()))
            .collect();

        // --- thermite-fft, single ---
        let plan = Planner::<f32>::new().plan_single(n, Direction::Forward);

        let mut aos = AlignedComplex::<f32>::zeroed(n);
        for (slot, z) in aos.iter_mut().zip(&signal) {
            *slot = *z;
        }

        let mut scratch = plan.make_scratch();

        group.bench_with_input(BenchmarkId::new("thermite-fft", n), &n, |b, _| {
            b.iter(|| plan.execute(black_box(&mut aos), black_box(&mut scratch)));
        });

        // --- rustfft ---
        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(n);

        let mut buffer: Vec<Complex32> = signal.iter().map(|z| Complex32::new(z.re, z.im)).collect();
        let mut rf_scratch = vec![Complex32::new(0.0, 0.0); fft.get_inplace_scratch_len()];

        group.bench_with_input(BenchmarkId::new("rustfft", n), &n, |b, _| {
            b.iter(|| fft.process_with_scratch(black_box(&mut buffer), black_box(&mut rf_scratch)));
        });
    }

    group.finish();
}

/// [`bench_single_vs_rustfft`] at f64. AVX2 runs f64 at 4 lanes, so the planar path starts
/// at N = 16 and there are no interleaved codelets.
fn bench_single_f64_vs_rustfft(c: &mut Criterion) {
    use rustfft::num_complex::Complex64;

    let mut group = c.benchmark_group("single_f64");

    for n in [8usize, 16, 32, 64, 128, 256, 512, 1024, 4096, 16384] {
        group.throughput(Throughput::Elements(n as u64));

        let signal: Vec<TComplex<f64>> = (0..n)
            .map(|i| TComplex::new((i as f64 * 0.1).sin(), (i as f64 * 0.3).cos()))
            .collect();

        let plan = Planner::<f64>::new().plan_single(n, Direction::Forward);

        let mut aos = AlignedComplex::<f64>::zeroed(n);
        for (slot, z) in aos.iter_mut().zip(&signal) {
            *slot = *z;
        }

        let mut scratch = plan.make_scratch();

        group.bench_with_input(BenchmarkId::new("thermite-fft", n), &n, |b, _| {
            b.iter(|| plan.execute(black_box(&mut aos), black_box(&mut scratch)));
        });

        let mut planner = FftPlanner::<f64>::new();
        let fft = planner.plan_fft_forward(n);

        let mut buffer: Vec<Complex64> = signal.iter().map(|z| Complex64::new(z.re, z.im)).collect();
        let mut rf_scratch = vec![Complex64::new(0.0, 0.0); fft.get_inplace_scratch_len()];

        group.bench_with_input(BenchmarkId::new("rustfft", n), &n, |b, _| {
            b.iter(|| fft.process_with_scratch(black_box(&mut buffer), black_box(&mut rf_scratch)));
        });
    }

    group.finish();
}

/// Large-N single-transform sweep across the L2/L3/DRAM cliff. The ratio
/// thermite/rustfft at each N shows the cache-blocking gap: RustFFT's mixed-radix stays
/// cache-resident while our flat Stockham chain sweeps the whole buffer every stage.
///
/// Each size times the planar path with a flat interior (`flat`), with the six-step interior
/// (`six-step`), the two-pass path (`two-pass`), and RustFFT, in one run. Groups
/// `single_large_f32` and `single_large_f64`.
fn bench_single_large(c: &mut Criterion) {
    macro_rules! large {
        ($E:ty, $group:literal, $pows:expr) => {{
            let mut group = c.benchmark_group($group);
            group.sample_size(10);

            for pow in $pows {
                let n = 1usize << pow;
                group.throughput(Throughput::Elements(n as u64));

                let signal: Vec<TComplex<$E>> = (0..n)
                    .map(|i| TComplex::new((i as $E * 0.1).sin(), (i as $E * 0.3).cos()))
                    .collect();

                let mut aos = AlignedComplex::<$E>::zeroed(n);
                for (slot, z) in aos.iter_mut().zip(&signal) {
                    *slot = *z;
                }
                for (name, kind) in [("flat", 0), ("six-step", 1), ("two-pass", 2)] {
                    let plan = Planner::<$E>::new().plan_single(n, Direction::Forward);
                    let plan = match kind {
                        0 => plan.__with_interior(false),
                        1 => plan.__with_interior(true),
                        _ => plan.__with_two_pass(),
                    };
                    let mut scratch = plan.make_scratch();

                    group.bench_with_input(BenchmarkId::new(name, pow), &n, |b, _| {
                        b.iter(|| plan.execute(black_box(&mut aos), black_box(&mut scratch)));
                    });
                }

                let mut planner = FftPlanner::<$E>::new();
                let fft = planner.plan_fft_forward(n);
                let mut buffer: Vec<rustfft::num_complex::Complex<$E>> =
                    signal.iter().map(|z| rustfft::num_complex::Complex::new(z.re, z.im)).collect();
                let mut rf_scratch =
                    vec![rustfft::num_complex::Complex::<$E>::new(0.0, 0.0); fft.get_inplace_scratch_len()];

                group.bench_with_input(BenchmarkId::new("rustfft", pow), &n, |b, _| {
                    b.iter(|| fft.process_with_scratch(black_box(&mut buffer), black_box(&mut rf_scratch)));
                });
            }
            group.finish();
        }};
    }

    // 2^16 (512 KB f32, L2) .. 2^24 (128 MB f32, DRAM).
    large!(f32, "single_large_f32", [16usize, 17, 18, 19, 20, 21, 22, 23, 24]);
    large!(f64, "single_large_f64", [16usize, 17, 18, 19, 20, 21, 22, 24]);
}

/// Large-N batched lane-major sweep: `lanes` transforms per iteration through
/// `execute_batched` with the flat chain (`flat`) and the two-pass form, out of place
/// (`two-pass`) and in place (`in-place`), against
/// RustFFT running the same `lanes` transforms serially. Groups `batched_large_f32` and
/// `batched_large_f64`.
fn bench_batched_large(c: &mut Criterion) {
    macro_rules! large {
        ($E:ty, $group:literal, $pows:expr) => {{
            let lanes = Planner::<$E>::new().lanes();
            let mut group = c.benchmark_group($group);
            group.sample_size(10);

            for pow in $pows {
                let n = 1usize << pow;
                group.throughput(Throughput::Elements((n * lanes) as u64));

                let value = |i: usize| TComplex::new((i as $E * 0.1).sin(), (i as $E * 0.3).cos());

                for (name, on, in_place) in [("flat", false, false), ("two-pass", true, false), ("in-place", true, true)] {
                    let plan = Planner::<$E>::new()
                        .plan_forward(n)
                        .__with_batched_two_pass(on)
                        .__with_batched_in_place(in_place);
                    let mut data = filled(&plan, plan.make_buffer(1), value);
                    let mut scratch = plan.make_scratch();

                    group.bench_with_input(BenchmarkId::new(name, pow), &n, |b, _| {
                        b.iter(|| plan.execute_batched(black_box(&mut data), black_box(&mut scratch)));
                    });
                }

                let mut planner = FftPlanner::<$E>::new();
                let fft = planner.plan_fft_forward(n);
                let mut buffer: Vec<rustfft::num_complex::Complex<$E>> = (0..n * lanes)
                    .map(|i| {
                        let z = value(i);
                        rustfft::num_complex::Complex::new(z.re, z.im)
                    })
                    .collect();
                let mut rf_scratch =
                    vec![rustfft::num_complex::Complex::<$E>::new(0.0, 0.0); fft.get_inplace_scratch_len()];

                group.bench_with_input(BenchmarkId::new("rustfft", pow), &n, |b, _| {
                    b.iter(|| fft.process_with_scratch(black_box(&mut buffer), black_box(&mut rf_scratch)));
                });
            }
            group.finish();
        }};
    }

    large!(f32, "batched_large_f32", [14usize, 15, 16, 17, 18, 19, 20, 21, 22]);
    large!(f64, "batched_large_f64", [14usize, 15, 16, 17, 18, 19, 20, 21, 22]);
}

#[cfg(target_arch = "x86_64")]
type C4 = TComplex<Vector<<X86V3 as Simd>::f32x4>>;

/// The flat batched chain at the AVX2 backend's 4-lane `f32` block.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn flat4(plan: &Plan<f32>, data: &mut [C4], scratch: &mut [C4]) {
    thermite_fft::execute_generic::<C4>(plan, data, scratch);
}

/// Batched f32 at 4 lanes (`*4`, half the group bytes) vs the native 8 (`*8`), flat and
/// two-pass, against one RustFFT transform: throughput is per transform element, so rows
/// compare directly. Tests the cache-footprint theory at 2^18. Group `batched_lanes_f32`.
#[cfg(target_arch = "x86_64")]
fn bench_batched_lanes(c: &mut Criterion) {
    use thermite_fft::internals::algorithm::twopass::execute_lane_major;

    let mut group = c.benchmark_group("batched_lanes_f32");
    group.sample_size(10);

    for pow in [16usize, 17, 18, 19, 20] {
        let n = 1usize << pow;

        for (name, on) in [("flat8", false), ("tp8", true)] {
            let plan = Planner::<f32>::new().plan_forward(n).__with_batched_two_pass(on);
            let mut data = filled(&plan, plan.make_buffer(1), |i| TComplex::new((i as f32 * 0.1).sin(), 0.5));
            let mut scratch = plan.make_scratch();
            group.throughput(Throughput::Elements((n * data.lanes()) as u64));
            group.bench_with_input(BenchmarkId::new(name, pow), &n, |b, _| {
                b.iter(|| plan.execute_batched(black_box(&mut data), black_box(&mut scratch)));
            });
        }

        for (name, on) in [("flat4", false), ("tp4", true)] {
            let plan = Planner::<f32>::new().plan_forward(n).__with_batched_two_pass(on);
            let mut data = AlignedComplex::<f32>::zeroed(n * 4);
            for (i, slot) in data.iter_mut().enumerate() {
                *slot = TComplex::new((i as f32 * 0.1).sin(), 0.5);
            }
            let mut scratch = AlignedComplex::<f32>::zeroed(plan.scratch_blocks() * 4);
            group.throughput(Throughput::Elements((n * 4) as u64));
            group.bench_with_input(BenchmarkId::new(name, pow), &n, |b, _| {
                b.iter(|| {
                    let (d, s) = (data.as_blocks_mut::<C4>(), scratch.as_blocks_mut::<C4>());
                    match root_of(&plan) {
                        Node::Stockham { two_pass: Some(tp), .. } if on => execute_lane_major::<C4>(tp, d, s, None),
                        // SAFETY: AVX2 + FMA host (this bench's backend).
                        _ => unsafe { flat4(&plan, d, s) },
                    }
                    black_box(&mut data);
                });
            });
        }

        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(n);
        let mut buffer = vec![Complex32::new(0.5, 0.25); n];
        let mut rf_scratch = vec![Complex32::new(0.0, 0.0); fft.get_inplace_scratch_len()];
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::new("rustfft", pow), &n, |b, _| {
            b.iter(|| fft.process_with_scratch(black_box(&mut buffer), black_box(&mut rf_scratch)));
        });
    }
    group.finish();
}

/// The batched two-pass form at each pass-A length `N2` (`n2-<N2>`), f32, for tuning
/// `LaneMajorTwoPass::factors`. Group `batched_split_f32`.
fn bench_batched_split(c: &mut Criterion) {
    use thermite_fft::internals::algorithm::twopass::LaneMajorTwoPass;

    let lanes = Planner::<f32>::new().lanes();
    let mut group = c.benchmark_group("batched_split_f32");
    group.sample_size(10);

    for pow in [18usize, 19, 20, 22] {
        let n = 1usize << pow;
        group.throughput(Throughput::Elements((n * lanes) as u64));

        for n2 in [128usize, 256, 512, 1024, 2048] {
            let mut plan = Planner::<f32>::new().plan_forward(n);
            // SAFETY: the two-pass form is built for this plan's length and direction.
            if let Node::Stockham { two_pass, .. } = unsafe { root_of_mut(&mut plan) } {
                let mut tp = LaneMajorTwoPass::with_split(n / n2, n2, Direction::Forward).expect("smooth split");
                tp.min_bytes = 0;
                *two_pass = Some(Box::new(tp));
            }

            let mut data = filled(&plan, plan.make_buffer(1), |i| TComplex::new((i as f32 * 0.1).sin(), 0.5));
            let mut scratch = plan.make_scratch();

            group.bench_with_input(BenchmarkId::new(format!("n2-{n2}"), pow), &n, |b, _| {
                b.iter(|| plan.execute_batched(black_box(&mut data), black_box(&mut scratch)));
            });
        }
    }
    group.finish();
}

/// **Transpose in isolation.** The six-step's residual gap to RustFFT is the
/// _bandwidth efficiency_ of its memory passes, and the three block transposes dominate that. This
/// times one `transpose_blocks` of the interior block buffer at the 2^22 (32 MB) and 2^24 (128 MB)
/// sizes (pure cache-line relocation, no FFT), so transpose changes can be measured without the
/// rest of the algorithm. Throughput is bytes touched (read + write = 2 * blocks * 64).
///
/// The block matrix is `l1 x l2` (balanced pow2 split, as `sixstep::factor`): 2^22 -> 512x1024,
/// 2^24 -> 1024x2048. Runs through `sixstep::__asm_probe_transpose` (the AVX2 monomorphization of
/// the private `transpose_blocks`).
#[cfg(target_arch = "x86_64")]
fn bench_transpose(c: &mut Criterion) {
    use thermite_fft::internals::algorithm::sixstep;

    let mut group = c.benchmark_group("transpose_blocks_f32");
    group.sample_size(20);

    // (pow, l1, l2): m = 2^(pow-3) interior blocks (LANES=8), balanced l1*l2 = m.
    for &(pow, l1, l2) in &[(22usize, 512usize, 1024usize), (24, 1024, 2048)] {
        let blocks = l1 * l2;
        debug_assert_eq!(blocks, 1usize << (pow - 3));
        // read + write, 64 bytes per block.
        group.throughput(Throughput::Bytes(
            (2 * blocks * core::mem::size_of::<TComplex<IV>>()) as u64,
        ));

        let src: Vec<TComplex<IV>> = (0..blocks)
            .map(|i| TComplex::from_parts(IV::splat(i as f32), IV::splat(-(i as f32))))
            .collect();
        let mut dst: Vec<TComplex<IV>> = vec![TComplex::from_parts(IV::splat(0.0), IV::splat(0.0)); blocks];

        group.bench_with_input(BenchmarkId::new("transpose", pow), &pow, |b, _| {
            b.iter(|| sixstep::__asm_probe_transpose(black_box(&src), black_box(&mut dst), l1, l2));
        });
    }
    group.finish();
}

/// **Mid-N planar single path, phase-isolated** (N=256..16384). These sizes are
/// cache-resident, so any gap is structural instruction/pass overhead, not memory.
/// This times the three phases separately: prologue (AoS->blocks, DFT-8 + transpose8), interior
/// (flat Stockham on m = N/8 blocks), and epilogue (blocks->AoS). That way the dominant cost
/// is visible
/// before deciding what to optimize (a bigger codelet, a faster transpose8, a fused epilogue, ...).
#[cfg(target_arch = "x86_64")]
fn bench_single_phases(c: &mut Criterion) {
    use thermite_fft::internals::algorithm::single;

    let mut group = c.benchmark_group("single_phases_f32");

    for n in [256usize, 1024, 4096, 16384] {
        let m = n / 8;
        group.throughput(Throughput::Elements(n as u64));

        let parts = single::plan::<f32>(n, 8, Direction::Forward);

        let aos: Vec<TComplex<f32>> = (0..n)
            .map(|i| TComplex::new((i as f32 * 0.1).sin(), (i as f32 * 0.3).cos()))
            .collect();
        let mut work: Vec<TComplex<IV>> = vec![TComplex::from_parts(IV::splat(0.0), IV::splat(0.0)); m];
        let mut scratch: Vec<TComplex<IV>> = vec![TComplex::from_parts(IV::splat(0.0), IV::splat(0.0)); m];
        let mut aos_out = aos.clone();

        group.bench_with_input(BenchmarkId::new("prologue", n), &n, |b, _| {
            b.iter(|| {
                single::__probe_prologue8_f32(
                    black_box(&aos),
                    black_box(&mut work),
                    black_box(&parts.prologue_tw_re),
                    black_box(&parts.prologue_tw_im),
                    Direction::Forward,
                )
            });
        });

        group.bench_with_input(BenchmarkId::new("interior", n), &n, |b, _| {
            b.iter(|| {
                single::__probe_interior8_f32(
                    black_box(&mut work),
                    black_box(&mut scratch),
                    black_box(&parts.inner_schedule),
                    black_box(&parts.inner_twiddles),
                    Direction::Forward,
                )
            });
        });

        group.bench_with_input(BenchmarkId::new("epilogue", n), &n, |b, _| {
            b.iter(|| single::__probe_epilogue8_f32(black_box(&work), black_box(&mut aos_out)));
        });
    }
    group.finish();
}

/// Sub-prologue micro-probe: isolate the 8x8 `transpose8` (+ 8 loads + 8 stores, no DFT/twiddle)
/// against the full fused N=64 codelet (adds 2xDFT8 + 7 twiddle muls). If the two are close, the
/// prologue's cost is the transpose/marshalling shuffles, not the arithmetic, which is what the
/// phase profile suggests. Uses the existing `single::__asm_probe_*` monomorphic AVX2 probes.
#[cfg(target_arch = "x86_64")]
fn bench_prologue_internals(c: &mut Criterion) {
    use thermite_fft::internals::algorithm::single;

    let mut group = c.benchmark_group("prologue_internals_f32");
    group.throughput(Throughput::Elements(64));

    let mut aos: Vec<TComplex<f32>> = (0..64)
        .map(|i| TComplex::new((i as f32 * 0.1).sin(), (i as f32 * 0.3).cos()))
        .collect();

    group.bench_function("transpose8+ld+st", |b| {
        b.iter(|| single::__asm_probe_transpose8(black_box(&mut aos)));
    });

    let tw_re: Vec<f32> = (0..56).map(|i| (i as f32 * 0.05).cos()).collect();
    let tw_im: Vec<f32> = (0..56).map(|i| (i as f32 * 0.05).sin()).collect();
    group.bench_function("fused64", |b| {
        b.iter(|| single::__asm_probe_fused64(black_box(&mut aos), black_box(&tw_re), black_box(&tw_im)));
    });

    group.finish();
}

/// One radix-4 Stockham body stage at f32x8, per stride `s`, over buffers sized for L1, L2
/// and L3. Throughput is in blocks, so the reported rate is blocks per second for one stage.
#[cfg(target_arch = "x86_64")]
fn bench_stage4(c: &mut Criterion) {
    use thermite_fft::internals::algorithm::stockham::__asm_probe_stage4;

    type V = Vector<<X86V3 as Simd>::f32x8>;
    type C = TComplex<V>;

    let mut group = c.benchmark_group("stage4_f32x8");

    for blocks in [256usize, 4096, 65536] {
        // One allocation holding both buffers, so their relative page offset is controlled:
        // `dst` starts `blocks` blocks after `src` (same page offset, the 4K-aliasing case) or
        // one block further (offset by a cache line).
        let mut buf: Vec<C> = (0..2 * blocks + 1)
            .map(|i| C::from_parts(V::splat((i as f32 * 0.1).sin()), V::splat((i as f32 * 0.3).cos())))
            .collect();

        let tw: Vec<TComplex<f32>> = (0..3 * blocks / 4)
            .map(|i| TComplex::new((i as f32 * 0.01).cos(), (i as f32 * 0.01).sin()))
            .collect();

        group.throughput(Throughput::Elements(blocks as u64));

        let mut s = 1;
        while s <= blocks / 4 {
            let m = blocks / (4 * s);

            for (label, gap) in [("same-offset", 0usize), ("offset64", 1)] {
                let (src, rest) = buf.split_at_mut(blocks);
                let dst = &mut rest[gap..gap + blocks];

                group.bench_with_input(BenchmarkId::new(format!("blocks{blocks}-{label}"), s), &s, |b, _| {
                    b.iter(|| __asm_probe_stage4(black_box(&*src), black_box(&mut *dst), black_box(&tw), m, s));
                });
            }

            s *= 16;
        }
    }

    group.finish();
}

criterion_group!(
    benches,
    bench_stage4,
    bench_vs_rustfft,
    bench_single_vs_rustfft,
    bench_single_f64_vs_rustfft,
    bench_single_large,
    bench_batched_large,
    bench_batched_split,
    bench_batched_lanes,
    bench_transpose,
    bench_single_phases,
    bench_prologue_internals,
    bench_radix,
    bench_interleaved,
    bench_codelet16,
    bench_codelet32,
    bench_codelet64,
    nd::bench_nd,
    bench_non_pow2,
    bench_batched_aos,
    bench_batched_small,
    bench_real_single,
    bench_real_small,
    bench_twiddle_storage,
    bench_out_of_place,
    bench_destroy,
    bench_small_pow2,
    bench_policy_size
);

/// `SizeFft` (no generated bodies or codelets) vs `DefaultFft`, same run: single and
/// lane-major batched at small, mid and large N. Groups `policy_size_{f32,f64}`, ids
/// `<form>-<policy>/<N>`.
fn bench_policy_size(c: &mut Criterion) {
    use thermite_fft::SizeFft;

    macro_rules! sweep {
        ($E:ty, $group:literal) => {{
            let mut group = c.benchmark_group($group);
            let lanes = Planner::<$E>::new().lanes();

            for n in [8usize, 16, 32, 64, 128, 256, 1024, 4096, 1 << 16, 1 << 20] {
                group.sample_size(if n >= 1 << 16 { 10 } else { 50 });
                let sig = |len: usize| -> Vec<TComplex<$E>> {
                    (0..len).map(|i| TComplex::new((i as $E * 0.1).sin(), (i as $E * 0.3).cos())).collect()
                };

                macro_rules! policy {
                    ($label:literal, $planner:expr) => {{
                        let planner = $planner;
                        let single = planner.plan_single(n, Direction::Forward);
                        let mut data = AlignedComplex::<$E>::zeroed(n);
                        data.copy_from_slice(&sig(n));
                        let mut scratch = single.make_scratch();
                        group.throughput(Throughput::Elements(n as u64));
                        group.bench_with_input(BenchmarkId::new(concat!("single-", $label), n), &n, |b, _| {
                            b.iter(|| single.execute(black_box(&mut data), &mut scratch));
                        });

                        if n <= 1 << 16 {
                            let plan = planner.plan(n, Direction::Forward);
                            let s = sig(lanes * n);
                            let mut packed = filled(&plan, plan.make_buffer(1), |i| s[i]);
                            let mut bscratch = plan.make_scratch();
                            group.throughput(Throughput::Elements((lanes * n) as u64));
                            group.bench_with_input(BenchmarkId::new(concat!("batched-", $label), n), &n, |b, _| {
                                b.iter(|| plan.execute_batched(black_box(&mut packed), black_box(&mut bscratch)));
                            });
                        }
                    }};
                }

                policy!("default", Planner::<$E>::new());
                policy!("size", Planner::<$E>::with_policy::<SizeFft>());
            }
            group.finish();
        }};
    }

    sweep!(f32, "policy_size_f32");
    sweep!(f64, "policy_size_f64");
}

/// Small powers of two (and N = 5) in every form thermite-audio uses, each against RustFFT's
/// matching call, same run: single in place (`process_with_scratch`), single out of place
/// (`process_outofplace_with_scratch`), lane-major batched (`lanes` transforms) and AoS
/// batched (`4 lanes` signals), the RustFFT side running the same total data. Groups
/// `small_pow2_{f32,f64}`, ids `<form>/<N>` with `rf-<form>` for RustFFT.
fn bench_small_pow2(c: &mut Criterion) {
    macro_rules! sweep {
        ($E:ty, $group:literal) => {{
            type RC = rustfft::num_complex::Complex<$E>;
            let mut group = c.benchmark_group($group);
            let lanes = Planner::<$E>::new().lanes();
            let k = 4 * lanes;

            for n in [2usize, 4, 5, 8, 16, 32, 64, 128, 256, 512, 1024] {
                let sig = |len: usize| -> Vec<TComplex<$E>> {
                    (0..len).map(|i| TComplex::new((i as $E * 0.1).sin(), (i as $E * 0.3).cos())).collect()
                };
                let rf = |v: &[TComplex<$E>]| -> Vec<RC> { v.iter().map(|z| RC::new(z.re, z.im)).collect() };
                let fft = FftPlanner::<$E>::new().plan_fft_forward(n);
                let mut rs_in = vec![RC::new(0.0, 0.0); fft.get_inplace_scratch_len()];
                let mut rs_oop = vec![RC::new(0.0, 0.0); fft.get_outofplace_scratch_len()];

                // Single, in place and out of place.
                let single = Planner::<$E>::new().plan_single(n, Direction::Forward);
                let mut scratch = single.make_scratch();
                let input = sig(n);
                let mut data = AlignedComplex::<$E>::zeroed(n);
                data.copy_from_slice(&input);
                let mut out = AlignedComplex::<$E>::zeroed(n);
                let mut rbuf = rf(&input);
                let mut rin = rf(&input);
                let mut rout = rf(&input);
                group.throughput(Throughput::Elements(n as u64));
                group.bench_with_input(BenchmarkId::new("single", n), &n, |b, _| {
                    b.iter(|| single.execute(black_box(&mut data), &mut scratch));
                });
                group.bench_with_input(BenchmarkId::new("rf-single", n), &n, |b, _| {
                    b.iter(|| fft.process_with_scratch(black_box(&mut rbuf), &mut rs_in));
                });
                group.bench_with_input(BenchmarkId::new("to", n), &n, |b, _| {
                    b.iter(|| single.execute_to(black_box(&input), black_box(&mut out), &mut scratch));
                });
                group.bench_with_input(BenchmarkId::new("rf-to", n), &n, |b, _| {
                    b.iter(|| fft.process_outofplace_with_scratch(black_box(&mut rin), black_box(&mut rout), &mut rs_oop));
                });

                // Lane-major batched: `lanes` transforms.
                let plan = Planner::<$E>::new().plan(n, Direction::Forward);
                let s = sig(lanes * n);
                let mut packed = filled(&plan, plan.make_buffer(1), |i| s[i]);
                let mut bscratch = plan.make_scratch();
                let mut rbatch = rf(&sig(lanes * n));
                group.throughput(Throughput::Elements((lanes * n) as u64));
                group.bench_with_input(BenchmarkId::new("batched", n), &n, |b, _| {
                    b.iter(|| plan.execute_batched(black_box(&mut packed), black_box(&mut bscratch)));
                });
                group.bench_with_input(BenchmarkId::new("rf-batched", n), &n, |b, _| {
                    b.iter(|| fft.process_with_scratch(black_box(&mut rbatch), &mut rs_in));
                });

                // AoS batched: `k` back-to-back signals.
                let mut aos = sig(k * n);
                let mut asc = single.make_batched_aos_scratch();
                let mut raos = rf(&aos);
                group.throughput(Throughput::Elements((k * n) as u64));
                group.bench_with_input(BenchmarkId::new("aos", n), &n, |b, _| {
                    b.iter(|| single.execute_batched_aos(black_box(&mut aos), &mut asc));
                });
                group.bench_with_input(BenchmarkId::new("rf-aos", n), &n, |b, _| {
                    b.iter(|| fft.process_with_scratch(black_box(&mut raos), &mut rs_in));
                });
            }
            group.finish();
        }};
    }

    sweep!(f32, "small_pow2_f32");
    sweep!(f64, "small_pow2_f64");
}
criterion_main!(benches);

/// Destroy vs Preserve out of place, same run, against RustFFT's out-of-place call (which
/// clobbers its input, like Destroy). Single: `to` (`execute_to`), `destroy`
/// (`execute_to_destroying` on a Destroy plan). Batched (`lanes` transforms): `in-place`
/// (`execute_batched`), `to` (`execute_batched_to`), `destroy`
/// (`execute_batched_to_destroying`). Groups `destroy_{single,batched}_{f32,f64}`.
fn bench_destroy(c: &mut Criterion) {
    use thermite_fft::InputPolicy;

    macro_rules! single {
        ($E:ty, $group:literal) => {{
            let mut group = c.benchmark_group($group);
            group.sample_size(10);

            for pow in [18usize, 19, 20, 21, 22] {
                let n = 1usize << pow;
                group.throughput(Throughput::Elements(n as u64));

                let input: Vec<TComplex<$E>> = (0..n)
                    .map(|i| TComplex::new((i as $E * 0.1).sin(), (i as $E * 0.3).cos()))
                    .collect();
                let mut output = AlignedComplex::<$E>::zeroed(n);

                let plan = Planner::<$E>::new().plan_single(n, Direction::Forward);
                let mut scratch = plan.make_scratch();
                group.bench_with_input(BenchmarkId::new("to", pow), &n, |b, _| {
                    b.iter(|| plan.execute_to(black_box(&input), black_box(&mut output), &mut scratch));
                });
                drop(scratch);

                let dplan = Planner::<$E>::new().with_input(InputPolicy::Destroy).plan_single(n, Direction::Forward);
                let mut src = input.clone();
                let mut scratch = dplan.make_destroying_scratch();
                group.bench_with_input(BenchmarkId::new("destroy", pow), &n, |b, _| {
                    b.iter(|| dplan.execute_to_destroying(black_box(&mut src), black_box(&mut output), &mut scratch));
                });
                drop((scratch, src));

                let mut planner = FftPlanner::<$E>::new();
                let fft = planner.plan_fft_forward(n);
                let mut rin: Vec<rustfft::num_complex::Complex<$E>> =
                    input.iter().map(|z| rustfft::num_complex::Complex::new(z.re, z.im)).collect();
                let mut rout = rin.clone();
                let mut rs = vec![rustfft::num_complex::Complex::<$E>::new(0.0, 0.0); fft.get_outofplace_scratch_len()];
                group.bench_with_input(BenchmarkId::new("rustfft-oop", pow), &n, |b, _| {
                    b.iter(|| fft.process_outofplace_with_scratch(black_box(&mut rin), black_box(&mut rout), &mut rs));
                });
            }
            group.finish();
        }};
    }

    macro_rules! batched {
        ($E:ty, $group:literal) => {{
            let lanes = Planner::<$E>::new().lanes();
            let mut group = c.benchmark_group($group);
            group.sample_size(10);

            for pow in [18usize, 19, 20, 21, 22] {
                let n = 1usize << pow;
                group.throughput(Throughput::Elements((n * lanes) as u64));

                let value = |i: usize| TComplex::new((i as $E * 0.1).sin(), (i as $E * 0.3).cos());
                let plan = Planner::<$E>::new().plan_forward(n);
                let mut input = filled(&plan, plan.make_buffer(1), value);
                let mut output = plan.make_buffer(1);

                let mut scratch = plan.make_scratch();
                group.bench_with_input(BenchmarkId::new("in-place", pow), &n, |b, _| {
                    b.iter(|| plan.execute_batched(black_box(&mut output), black_box(&mut scratch)));
                });
                group.bench_with_input(BenchmarkId::new("to", pow), &n, |b, _| {
                    b.iter(|| plan.execute_batched_to(black_box(&input), black_box(&mut output), black_box(&mut scratch)));
                });
                drop(scratch);

                let dplan = Planner::<$E>::new().with_input(InputPolicy::Destroy).plan_forward(n);
                let mut scratch = dplan.make_destroying_scratch();
                group.bench_with_input(BenchmarkId::new("destroy", pow), &n, |b, _| {
                    b.iter(|| {
                        dplan.execute_batched_to_destroying(black_box(&mut input), black_box(&mut output), black_box(&mut scratch))
                    });
                });
                drop((scratch, input, output));

                let mut planner = FftPlanner::<$E>::new();
                let fft = planner.plan_fft_forward(n);
                let mut rin: Vec<rustfft::num_complex::Complex<$E>> = (0..n * lanes)
                    .map(|i| {
                        let z = value(i);
                        rustfft::num_complex::Complex::new(z.re, z.im)
                    })
                    .collect();
                let mut rout = rin.clone();
                let mut rs = vec![rustfft::num_complex::Complex::<$E>::new(0.0, 0.0); fft.get_outofplace_scratch_len()];
                group.bench_with_input(BenchmarkId::new("rustfft-oop", pow), &n, |b, _| {
                    b.iter(|| fft.process_outofplace_with_scratch(black_box(&mut rin), black_box(&mut rout), &mut rs));
                });
            }
            group.finish();
        }};
    }

    single!(f32, "destroy_single_f32");
    single!(f64, "destroy_single_f64");
    batched!(f32, "destroy_batched_f32");
    batched!(f64, "destroy_batched_f64");
}

/// Out-of-place single transforms, same run: `execute_to` (`to`) vs a copy plus in-place
/// `execute` (`copy+inplace`) vs RustFFT `process_outofplace_with_scratch` (which clobbers its
/// input). Real r2c: `execute_r2c` (`r2c-to`) vs the copying form (`r2c-copy`) vs realfft.
/// Groups `oop_f32` and `oop_f64`.
fn bench_out_of_place(c: &mut Criterion) {
    use realfft::RealFftPlanner;

    macro_rules! oop {
        ($E:ty, $group:literal) => {{
            let mut group = c.benchmark_group($group);

            // Small bodies (5, 13, 23), codelets (16..512), then the larger kinds.
            for n in [5usize, 13, 23, 16, 32, 64, 128, 256, 512, 257, 1024, 1030, 4096, 16384, 65536, 1 << 20] {
                group.throughput(Throughput::Elements(n as u64));
                if n >= 1 << 16 {
                    group.sample_size(20);
                }

                let input: Vec<TComplex<$E>> = (0..n)
                    .map(|i| TComplex::new((i as $E * 0.1).sin(), (i as $E * 0.3).cos()))
                    .collect();
                let mut output = AlignedComplex::<$E>::zeroed(n);

                let plan = Planner::<$E>::new().plan_single(n, Direction::Forward);
                let mut scratch = plan.make_scratch();

                group.bench_with_input(BenchmarkId::new("copy+inplace", n), &n, |b, _| {
                    b.iter(|| {
                        output.copy_from_slice(black_box(&input));
                        plan.execute(black_box(&mut output), &mut scratch)
                    });
                });
                group.bench_with_input(BenchmarkId::new("to", n), &n, |b, _| {
                    b.iter(|| plan.execute_to(black_box(&input), black_box(&mut output), &mut scratch));
                });

                let mut planner = FftPlanner::<$E>::new();
                let fft = planner.plan_fft_forward(n);
                let mut rin: Vec<rustfft::num_complex::Complex<$E>> =
                    input.iter().map(|z| rustfft::num_complex::Complex::new(z.re, z.im)).collect();
                let mut rout = rin.clone();
                let mut rs = vec![rustfft::num_complex::Complex::<$E>::new(0.0, 0.0); fft.get_outofplace_scratch_len()];
                group.bench_with_input(BenchmarkId::new("rustfft-oop", n), &n, |b, _| {
                    b.iter(|| fft.process_outofplace_with_scratch(black_box(&mut rin), black_box(&mut rout), &mut rs));
                });

                // Real r2c of 2n samples (an n-point inner transform).
                if !matches!(n, 256 | 257 | 1024 | 1030 | 4096 | 16384 | 65536 | 1048576) {
                    continue;
                }
                let rn = 2 * n;
                let x: Vec<$E> = (0..rn).map(|i| (i as $E * 0.1).sin()).collect();
                let fwd = Planner::<$E>::new().plan_real_single(rn, Direction::Forward).__with_small_body(false);
                let mut rsc = fwd.make_scratch();
                let mut spec = vec![TComplex::new(0.0 as $E, 0.0); n + 1];
                group.bench_with_input(BenchmarkId::new("r2c-copy", rn), &rn, |b, _| {
                    b.iter(|| fwd.__execute_r2c_copying(black_box(&x), black_box(&mut spec), &mut rsc));
                });
                group.bench_with_input(BenchmarkId::new("r2c-to", rn), &rn, |b, _| {
                    b.iter(|| fwd.execute_r2c(black_box(&x), black_box(&mut spec), &mut rsc));
                });

                let mut rp = RealFftPlanner::<$E>::new();
                let r2c = rp.plan_fft_forward(rn);
                let mut xin = x.clone();
                let mut rspec = r2c.make_output_vec();
                let mut rss = r2c.make_scratch_vec();
                group.bench_with_input(BenchmarkId::new("realfft-r2c", rn), &rn, |b, _| {
                    b.iter(|| r2c.process_with_scratch(black_box(&mut xin), black_box(&mut rspec), &mut rss).unwrap());
                });
            }
            group.finish();
        }};
    }

    oop!(f32, "oop_f32");
    oop!(f64, "oop_f64");
}

/// Non-power-of-two lengths (mixed radix 2/3/5/7 and Bluestein) against RustFFT, same run:
/// single f32 and f64 through `plan_single`, and batched f32 (`lanes` transforms per
/// iteration on both sides).
fn bench_non_pow2(c: &mut Criterion) {
    use rustfft::num_complex::Complex64;

    const NON_POW2: &[usize] = &[
        3, 5, 6, 7, 9, 10, 11, 12, 13, 15, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 29, 30, 31, 34, 35, 38, 44,
        46, 48, 52, 60, 68, 76, 81, 88, 97, 100, 135, 360, 1000, 1009,
    ];
    const NON_POW2_LARGE: &[usize] = &[1536, 3000, 4095, 6000, 10007, 12288];

    let sizes = || NON_POW2.iter().chain(NON_POW2_LARGE.iter()).copied();

    let mut group = c.benchmark_group("nonpow2_single_f32");
    for n in sizes() {
        group.throughput(Throughput::Elements(n as u64));

        let signal: Vec<TComplex<f32>> = (0..n)
            .map(|i| TComplex::new((i as f32 * 0.1).sin(), (i as f32 * 0.3).cos()))
            .collect();

        let plan = Planner::<f32>::new().plan_single(n, Direction::Forward);
        let mut aos = signal.clone();
        let mut scratch = plan.make_scratch();

        group.bench_with_input(BenchmarkId::new("thermite-fft", n), &n, |b, _| {
            b.iter(|| plan.execute(black_box(&mut aos), black_box(&mut scratch)));
        });

        let fft = FftPlanner::<f32>::new().plan_fft_forward(n);
        let mut buffer: Vec<Complex32> = signal.iter().map(|z| Complex32::new(z.re, z.im)).collect();
        let mut rf_scratch = vec![Complex32::new(0.0, 0.0); fft.get_inplace_scratch_len()];

        group.bench_with_input(BenchmarkId::new("rustfft", n), &n, |b, _| {
            b.iter(|| fft.process_with_scratch(black_box(&mut buffer), black_box(&mut rf_scratch)));
        });
    }
    group.finish();

    let mut group = c.benchmark_group("nonpow2_single_f64");
    for n in sizes() {
        group.throughput(Throughput::Elements(n as u64));

        let signal: Vec<TComplex<f64>> = (0..n)
            .map(|i| TComplex::new((i as f64 * 0.1).sin(), (i as f64 * 0.3).cos()))
            .collect();

        let plan = Planner::<f64>::new().plan_single(n, Direction::Forward);
        let mut aos = signal.clone();
        let mut scratch = plan.make_scratch();

        group.bench_with_input(BenchmarkId::new("thermite-fft", n), &n, |b, _| {
            b.iter(|| plan.execute(black_box(&mut aos), black_box(&mut scratch)));
        });

        let fft = FftPlanner::<f64>::new().plan_fft_forward(n);
        let mut buffer: Vec<Complex64> = signal.iter().map(|z| Complex64::new(z.re, z.im)).collect();
        let mut rf_scratch = vec![Complex64::new(0.0, 0.0); fft.get_inplace_scratch_len()];

        group.bench_with_input(BenchmarkId::new("rustfft", n), &n, |b, _| {
            b.iter(|| fft.process_with_scratch(black_box(&mut buffer), black_box(&mut rf_scratch)));
        });
    }
    group.finish();

    let lanes = Planner::<f32>::new().lanes();
    let mut group = c.benchmark_group("nonpow2_batched_f32");
    for n in sizes() {
        group.throughput(Throughput::Elements((n * lanes) as u64));

        let signals: Vec<Vec<TComplex<f32>>> = (0..lanes)
            .map(|l| {
                (0..n)
                    .map(|i| TComplex::new((i as f32 * 0.1 + l as f32).sin(), (i as f32 * 0.3).cos()))
                    .collect()
            })
            .collect();
        let views: Vec<&[TComplex<f32>]> = signals.iter().map(Vec::as_slice).collect();

        let plan = Planner::<f32>::new().plan_forward(n);
        let mut packed = plan.make_buffer(1);
        packed.pack(&views);
        let mut scratch = plan.make_scratch();

        group.bench_with_input(BenchmarkId::new("thermite-fft", n), &n, |b, _| {
            b.iter(|| plan.execute_batched(black_box(&mut packed), black_box(&mut scratch)));
        });

        let fft = FftPlanner::<f32>::new().plan_fft_forward(n);
        let mut buffer: Vec<Complex32> = signals.iter().flatten().map(|z| Complex32::new(z.re, z.im)).collect();
        let mut rf_scratch = vec![Complex32::new(0.0, 0.0); fft.get_inplace_scratch_len()];

        group.bench_with_input(BenchmarkId::new("rustfft", n), &n, |b, _| {
            b.iter(|| fft.process_with_scratch(black_box(&mut buffer), black_box(&mut rf_scratch)));
        });
    }
    group.finish();

    // Prime-radix stages vs Bluestein for the same lengths, batched f32, same run. The planner
    // takes the prime stages (when enabled), and the Bluestein plan is built by hand.
    let mut group = c.benchmark_group("prime_ab_batched_f32");
    for n in [11usize, 13, 17, 23, 31, 61, 1001, 4095] {
        group.throughput(Throughput::Elements((n * lanes) as u64));

        let signals: Vec<Vec<TComplex<f32>>> = (0..lanes)
            .map(|l| {
                (0..n)
                    .map(|i| TComplex::new((i as f32 * 0.1 + l as f32).sin(), (i as f32 * 0.3).cos()))
                    .collect()
            })
            .collect();
        let views: Vec<&[TComplex<f32>]> = signals.iter().map(Vec::as_slice).collect();

        let root = Node::Bluestein(Box::new(thermite_fft::internals::algorithm::bluestein::Bluestein::new(n, Direction::Forward)));
        // SAFETY: a node straight from its own constructor.
        let blue: Plan<f32> = unsafe { plan_of(root, Direction::Forward) };
        let planned = Planner::<f32>::new().plan_forward(n);

        for (label, plan) in [("planner", &planned), ("bluestein", &blue)] {
            let mut packed = plan.make_buffer(1);
            packed.pack(&views);
            let mut scratch = plan.make_scratch();

            group.bench_with_input(BenchmarkId::new(label, n), &n, |b, _| {
                b.iter(|| plan.execute_batched(black_box(&mut packed), black_box(&mut scratch)));
            });
        }

        let fft = FftPlanner::<f32>::new().plan_fft_forward(n);
        let mut buffer: Vec<Complex32> = signals.iter().flatten().map(|z| Complex32::new(z.re, z.im)).collect();
        let mut rf_scratch = vec![Complex32::new(0.0, 0.0); fft.get_inplace_scratch_len()];

        group.bench_with_input(BenchmarkId::new("rustfft", n), &n, |b, _| {
            b.iter(|| fft.process_with_scratch(black_box(&mut buffer), black_box(&mut rf_scratch)));
        });
    }
    group.finish();
}

/// Many AoS signals: `execute_batched_aos` against RustFFT on the same `k * N` buffer, against
/// `pack` + `execute_batched` + `unpack`, and against the lane-major kernel alone
/// (the floor). `k = 4 * lanes` signals per iteration on every side.
/// Batched N = 2..20: the straight-line planar body (`planar`) against the stage driver
/// (`stages`, the same plan with the body removed) and RustFFT running the same transforms, both
/// lane-major (`lanes` transforms) and AoS (`4 * lanes` signals through `execute_batched_aos`).
fn bench_batched_small(c: &mut Criterion) {
    macro_rules! group {
        ($E:ty, $C:ty, $name:literal) => {{
            let mut group = c.benchmark_group($name);
            let lanes = Planner::<$E>::new().lanes();
            let k = 4 * lanes;

            for n in (2usize..=20).chain([21, 33, 39]) {
                let planar = Planner::<$E>::new().plan(n, Direction::Forward);
                assert!(planar.__uses_small_body());
                let stages = Planner::<$E>::new().plan(n, Direction::Forward).__with_small_body(false);

                group.throughput(Throughput::Elements((n * lanes) as u64));
                let mut packed = filled(&planar, planar.make_buffer(1), |i| TComplex::new((i as $E * 0.1).sin(), (i as $E * 0.3).cos()));
                let mut scratch = planar.make_scratch();
                for (label, plan) in [("planar", &planar), ("stages", &stages)] {
                    group.bench_with_input(BenchmarkId::new(label, n), &n, |b, _| {
                        b.iter(|| plan.execute_batched(black_box(&mut packed), black_box(&mut scratch)));
                    });
                }
                let fft = FftPlanner::<$E>::new().plan_fft_forward(n);
                let mut buffer = vec![<$C>::new(0.5, 0.25); lanes * n];
                let mut rf_scratch = vec![<$C>::new(0.0, 0.0); fft.get_inplace_scratch_len()];
                group.bench_with_input(BenchmarkId::new("rustfft", n), &n, |b, _| {
                    b.iter(|| fft.process_with_scratch(black_box(&mut buffer), black_box(&mut rf_scratch)));
                });

                group.throughput(Throughput::Elements((k * n) as u64));
                let mut data: Vec<TComplex<$E>> = (0..k * n).map(|i| TComplex::new((i as $E * 0.1).sin(), 0.5)).collect();
                let mut ascratch = planar.make_batched_aos_scratch();
                for (label, plan) in [("aos-planar", &planar), ("aos-stages", &stages)] {
                    group.bench_with_input(BenchmarkId::new(label, n), &n, |b, _| {
                        b.iter(|| plan.execute_batched_aos(black_box(&mut data), black_box(&mut ascratch)));
                    });
                }
                let mut buffer = vec![<$C>::new(0.5, 0.25); k * n];
                group.bench_with_input(BenchmarkId::new("aos-rustfft", n), &n, |b, _| {
                    b.iter(|| fft.process_with_scratch(black_box(&mut buffer), black_box(&mut rf_scratch)));
                });
            }
            group.finish();
        }};
    }

    group!(f32, Complex32, "batched_small_f32");
    group!(f64, rustfft::num_complex::Complex64, "batched_small_f64");
}

fn bench_batched_aos(c: &mut Criterion) {
    let mut group = c.benchmark_group("batched_aos_f32");
    let lanes = Planner::<f32>::new().lanes();
    let k = 4 * lanes;

    for n in [64usize, 256, 1024, 4096, 16384, 12, 17, 22, 44, 48, 52, 100, 1000, 97] {
        group.throughput(Throughput::Elements((k * n) as u64));

        let signal: Vec<TComplex<f32>> = (0..k * n)
            .map(|i| TComplex::new((i as f32 * 0.1).sin(), (i as f32 * 0.3).cos()))
            .collect();

        let plan = Planner::<f32>::new().plan(n, Direction::Forward);
        let mut data = signal.clone();
        let mut ascratch = plan.make_batched_aos_scratch();
        let mut scratch = plan.make_scratch();

        group.bench_with_input(BenchmarkId::new("thermite-aos", n), &n, |b, _| {
            b.iter(|| plan.execute_batched_aos(black_box(&mut data), black_box(&mut ascratch)));
        });

        // Today's marshalling route: scalar pack, lane-major execute, scalar unpack.
        let mut packed = plan.make_buffer(4);

        // The floor: the lane-major kernel alone, no layout change.
        group.bench_with_input(BenchmarkId::new("thermite-lanemajor-only", n), &n, |b, _| {
            b.iter(|| plan.execute_batched(black_box(&mut packed), black_box(&mut scratch)));
        });

        // One single transform per signal.
        let single = Planner::<f32>::new().plan_single(n, Direction::Forward);
        let mut ss = single.make_scratch();
        group.bench_with_input(BenchmarkId::new("thermite-single-loop", n), &n, |b, _| {
            b.iter(|| {
                for x in black_box(&mut data).chunks_exact_mut(n) {
                    single.execute(x, &mut ss);
                }
            });
        });

        // The shipping entry point: picks one of the two above per plan.
        let mut bs = single.make_batched_aos_scratch();
        group.bench_with_input(BenchmarkId::new("thermite-single-batched-aos", n), &n, |b, _| {
            b.iter(|| single.execute_batched_aos(black_box(&mut data), &mut bs));
        });

        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(n);
        let mut buffer: Vec<Complex32> = signal.iter().map(|z| Complex32::new(z.re, z.im)).collect();
        let mut rf_scratch = vec![Complex32::new(0.0, 0.0); fft.get_inplace_scratch_len()];

        group.bench_with_input(BenchmarkId::new("rustfft", n), &n, |b, _| {
            b.iter(|| fft.process_with_scratch(black_box(&mut buffer), black_box(&mut rf_scratch)));
        });
    }

    group.finish();
}

/// One real signal: `RealSinglePlan` r2c / c2r against the `realfft` crate, f32 and f64.
fn bench_real_single(c: &mut Criterion) {
    use realfft::RealFftPlanner;

    macro_rules! real_group {
        ($E:ty, $name:literal) => {{
            let mut group = c.benchmark_group($name);

            for n in [64usize, 256, 1024, 4096, 16384] {
                group.throughput(Throughput::Elements(n as u64));

                let x: Vec<$E> = (0..n).map(|i| (i as $E * 0.1).sin()).collect();
                let h = n / 2;

                let fwd = Planner::<$E>::new().plan_real_single(n, Direction::Forward);
                let inv = Planner::<$E>::new().plan_real_single(n, Direction::Inverse);
                let mut scratch = AlignedComplex::<$E>::zeroed(fwd.scratch_len().max(inv.scratch_len()));
                let mut spec = vec![TComplex::new(0.0 as $E, 0.0); h + 1];
                let mut y = vec![0.0 as $E; n];

                group.bench_with_input(BenchmarkId::new("thermite-r2c", n), &n, |b, _| {
                    b.iter(|| fwd.execute_r2c(black_box(&x), black_box(&mut spec), &mut scratch));
                });
                group.bench_with_input(BenchmarkId::new("thermite-c2r", n), &n, |b, _| {
                    b.iter(|| inv.execute_c2r(black_box(&spec), black_box(&mut y), &mut scratch));
                });

                // The N/2 complex transform alone: r2c minus this is the copy + split pass.
                let half = Planner::<$E>::new().plan_single(h, Direction::Forward);
                let mut hz = vec![TComplex::new(0.0 as $E, 0.0); h];
                let mut hs = half.make_scratch();
                group.bench_with_input(BenchmarkId::new("thermite-inner-c2c", n), &n, |b, _| {
                    b.iter(|| half.execute(black_box(&mut hz), &mut hs));
                });

                let mut planner = RealFftPlanner::<$E>::new();
                let r2c = planner.plan_fft_forward(n);
                let c2r = planner.plan_fft_inverse(n);
                let mut rin = x.clone();
                let mut rspec = r2c.make_output_vec();
                let mut rs = r2c.make_scratch_vec();
                let mut rout = c2r.make_output_vec();
                let mut cs = c2r.make_scratch_vec();

                // realfft clobbers its input, so both sides do one copy-free transform per iter
                // on warm buffers. The result values are irrelevant to timing.
                group.bench_with_input(BenchmarkId::new("realfft-r2c", n), &n, |b, _| {
                    b.iter(|| r2c.process_with_scratch(black_box(&mut rin), black_box(&mut rspec), &mut rs).unwrap());
                });
                for z in rspec.iter_mut() {
                    *z = Default::default();
                }
                group.bench_with_input(BenchmarkId::new("realfft-c2r", n), &n, |b, _| {
                    b.iter(|| c2r.process_with_scratch(black_box(&mut rspec), black_box(&mut rout), &mut cs).unwrap());
                });
            }

            group.finish();
        }};
    }

    real_group!(f32, "real_single_f32");
    real_group!(f64, "real_single_f64");
}

/// Small real lengths: the straight-line real bodies (`body`) vs the `N/2` complex plan +
/// split/merge pass (`split`), same run, and `realfft`. Single: one signal. Batched: `lanes`
/// signals lane-major, realfft on `lanes` signals one after another.
fn bench_real_small(c: &mut Criterion) {
    use realfft::RealFftPlanner;

    macro_rules! real_group {
        ($E:ty, $single:literal, $batched:literal) => {{
            let mut group = c.benchmark_group($single);
            for n in (4usize..=26).step_by(2) {
                group.throughput(Throughput::Elements(n as u64));
                let x: Vec<$E> = (0..n).map(|i| (i as $E * 0.1).sin()).collect();
                let h = n / 2;
                let mut spec = vec![TComplex::new(0.0 as $E, 0.0); h + 1];
                let mut y = vec![0.0 as $E; n];

                for (label, small) in [("body", true), ("split", false)] {
                    let fwd = Planner::<$E>::new().plan_real_single(n, Direction::Forward).__with_small_body(small);
                    let inv = Planner::<$E>::new().plan_real_single(n, Direction::Inverse).__with_small_body(small);
                    let mut scratch = AlignedComplex::<$E>::zeroed(fwd.scratch_len().max(inv.scratch_len()));
                    group.bench_with_input(BenchmarkId::new(format!("{label}-r2c"), n), &n, |b, _| {
                        b.iter(|| fwd.execute_r2c(black_box(&x), black_box(&mut spec), &mut scratch));
                    });
                    group.bench_with_input(BenchmarkId::new(format!("{label}-c2r"), n), &n, |b, _| {
                        b.iter(|| inv.execute_c2r(black_box(&spec), black_box(&mut y), &mut scratch));
                    });
                }

                let mut planner = RealFftPlanner::<$E>::new();
                let r2c = planner.plan_fft_forward(n);
                let c2r = planner.plan_fft_inverse(n);
                let mut rin = x.clone();
                let mut rspec = r2c.make_output_vec();
                let mut rs = r2c.make_scratch_vec();
                let mut rout = c2r.make_output_vec();
                let mut cs = c2r.make_scratch_vec();
                group.bench_with_input(BenchmarkId::new("realfft-r2c", n), &n, |b, _| {
                    b.iter(|| r2c.process_with_scratch(black_box(&mut rin), black_box(&mut rspec), &mut rs).unwrap());
                });
                for z in rspec.iter_mut() {
                    *z = Default::default();
                }
                group.bench_with_input(BenchmarkId::new("realfft-c2r", n), &n, |b, _| {
                    b.iter(|| c2r.process_with_scratch(black_box(&mut rspec), black_box(&mut rout), &mut cs).unwrap());
                });
            }
            group.finish();

            let mut group = c.benchmark_group($batched);
            let lanes = Planner::<$E>::new().lanes();
            for n in (4usize..=26).step_by(2) {
                group.throughput(Throughput::Elements((n * lanes) as u64));
                for (label, small) in [("body", true), ("split", false)] {
                    let fwd = Planner::<$E>::new().plan_real_forward(n).__with_small_body(small);
                    let inv = Planner::<$E>::new().plan_real_inverse(n).__with_small_body(small);
                    let mut sig = fwd.make_signal_buffer();
                    for t in 0..lanes {
                        let x: Vec<$E> = (0..n).map(|i| ((t * n + i) as $E * 0.1).sin()).collect();
                        sig.pack_real(t, &x);
                    }
                    let mut spec = fwd.make_spectrum_buffer();
                    let mut back = fwd.make_signal_buffer();
                    let mut scratch = AlignedComplex::<$E>::zeroed(fwd.scratch_len().max(inv.scratch_len()));
                    group.bench_with_input(BenchmarkId::new(format!("{label}-r2c"), n), &n, |b, _| {
                        b.iter(|| fwd.execute_batched(black_box(&sig), black_box(&mut spec), &mut scratch));
                    });
                    group.bench_with_input(BenchmarkId::new(format!("{label}-c2r"), n), &n, |b, _| {
                        b.iter(|| inv.execute_batched(black_box(&spec), black_box(&mut back), &mut scratch));
                    });
                }

                let mut planner = RealFftPlanner::<$E>::new();
                let r2c = planner.plan_fft_forward(n);
                let c2r = planner.plan_fft_inverse(n);
                let mut rin = vec![0.5 as $E; n];
                let mut rspec = r2c.make_output_vec();
                let mut rs = r2c.make_scratch_vec();
                let mut rout = c2r.make_output_vec();
                let mut cs = c2r.make_scratch_vec();
                group.bench_with_input(BenchmarkId::new("realfft-r2c", n), &n, |b, _| {
                    b.iter(|| {
                        for _ in 0..lanes {
                            r2c.process_with_scratch(black_box(&mut rin), black_box(&mut rspec), &mut rs).unwrap();
                        }
                    });
                });
                for z in rspec.iter_mut() {
                    *z = Default::default();
                }
                group.bench_with_input(BenchmarkId::new("realfft-c2r", n), &n, |b, _| {
                    b.iter(|| {
                        for _ in 0..lanes {
                            c2r.process_with_scratch(black_box(&mut rspec), black_box(&mut rout), &mut cs).unwrap();
                        }
                    });
                });
            }
            group.finish();
        }};
    }

    real_group!(f32, "real_small_single_f32", "real_small_batched_f32");
    real_group!(f64, "real_small_single_f64", "real_small_batched_f64");
}

/// The batched contenders of [`bench_twiddle_storage`]: flat tables, then the two-level
/// policies.
fn twiddle_variants() -> [(&'static str, Option<twiddles::TwoLevelPolicy>); 4] {
    [
        ("flat", None),
        ("tl-all", Some(twiddles::TwoLevelPolicy::All)),
        ("tl-above-l2", Some(twiddles::TwoLevelPolicy::AboveBytes(512 << 10))),
        ("tl-stride4", Some(twiddles::TwoLevelPolicy::StrideAtLeast(4))),
    ]
}

/// Complex twiddle entries a plan holds, every table.
fn plan_twiddle_entries<E: thermite_fft::FftReal, P: thermite_fft::FftPolicy>(plan: &Plan<E, P>) -> usize {
    match root_of(plan) {
        Node::Stockham { twiddles, two_level, .. } => twiddles.len() + two_level.as_ref().map_or(0, |t| t.entries()),
        _ => 0,
    }
}

/// Complex twiddle entries a single plan's planar path holds (prologue, interior, compact).
fn single_twiddle_entries<E: FftReal>(parts: &thermite_fft::internals::algorithm::single::SingleParts<E>) -> usize {
    parts.prologue_tw_re.len() + parts.inner_twiddles.len() + parts.compact.as_ref().map_or(0, |c| c.entries())
}

/// Relative RMS and max error of `got` against `want`, in units of `sqrt(log2 N) * eps`.
fn error_in_model_units(got: &[(f64, f64)], want: &[(f64, f64)], eps: f64) -> (f64, f64) {
    let n = want.len();
    let (mut e2, mut r2, mut emax) = (0.0f64, 0.0f64, 0.0f64);
    for (g, w) in got.iter().zip(want) {
        let e = (g.0 - w.0).hypot(g.1 - w.1);
        e2 += e * e;
        r2 += w.0 * w.0 + w.1 * w.1;
        emax = emax.max(e);
    }
    let unit = (n.trailing_zeros() as f64).sqrt() * eps;
    let rms_ref = (r2 / n as f64).sqrt();
    ((e2 / r2).sqrt() / unit, emax / rms_ref / unit)
}

/// A deterministic test signal value.
fn signal_value(i: usize, l: usize) -> (f64, f64) {
    let x = ((i * 7919 + l * 104_729) % 1_000_003) as f64 / 1_000_003.0;
    (x * 2.0 - 1.0, (x * 13.7).sin())
}

/// One-shot accuracy report (not timed): flat vs two-level, batched f32/f64 and single f32,
/// against RustFFT at f64 on the same (element-exact) inputs.
fn report_twiddle_accuracy() {
    use rustfft::num_complex::Complex64;

    let mut planner = FftPlanner::<f64>::new();

    for pow in [12usize, 16, 20] {
        let n = 1usize << pow;
        let fft = planner.plan_fft_forward(n);

        macro_rules! batched {
            ($E:ty) => {{
                let lanes = Planner::<$E>::new().lanes();
                let signals: Vec<Vec<TComplex<$E>>> = (0..lanes)
                    .map(|l| {
                        (0..n)
                            .map(|i| {
                                let (re, im) = signal_value(i, l);
                                TComplex::new(re as $E, im as $E)
                            })
                            .collect()
                    })
                    .collect();
                let views: Vec<&[TComplex<$E>]> = signals.iter().map(Vec::as_slice).collect();

                let want: Vec<Vec<(f64, f64)>> = signals
                    .iter()
                    .map(|s| {
                        let mut buf: Vec<Complex64> = s.iter().map(|z| Complex64::new(z.re as f64, z.im as f64)).collect();
                        fft.process(&mut buf);
                        buf.iter().map(|z| (z.re, z.im)).collect()
                    })
                    .collect();

                macro_rules! one {
                    ($label:expr, $plan:expr) => {{
                    let label = $label;
                    let plan = $plan;
                    let mut data = plan.make_buffer(1);
                    let mut scratch = plan.make_scratch();
                    data.pack(&views);
                    plan.execute_batched(&mut data, &mut scratch);

                    let (mut rms, mut max) = (0.0f64, 0.0f64);
                    let mut out = vec![TComplex::new(0.0 as $E, 0.0); n];
                    for (lane, w) in want.iter().enumerate() {
                        data.unpack(lane, &mut out);
                        let got: Vec<(f64, f64)> = out.iter().map(|z| (z.re as f64, z.im as f64)).collect();
                        let (r, m) = error_in_model_units(&got, w, <$E>::EPSILON as f64);
                        rms = rms.max(r);
                        max = max.max(m);
                    }
                    eprintln!(
                        "accuracy batched {} 2^{pow} {label}: rms {rms:.3}, max {max:.3} (x sqrt(log2 N) eps)",
                        stringify!($E)
                    );
                    }};
                }
                for (label, policy) in twiddle_variants() {
                    match policy {
                        None => one!(label, Planner::<$E>::new().plan_forward(n)),
                        Some(p) => one!(label, Planner::<$E>::with_policy::<CompactFft>().plan_two_level(n, Direction::Forward, p)),
                    }
                }
            }};
        }

        batched!(f32);
        batched!(f64);

        // Single f32: flat vs compact.
        let signal: Vec<TComplex<f32>> = (0..n)
            .map(|i| {
                let (re, im) = signal_value(i, 0);
                TComplex::new(re as f32, im as f32)
            })
            .collect();
        let mut buf: Vec<Complex64> = signal.iter().map(|z| Complex64::new(z.re as f64, z.im as f64)).collect();
        fft.process(&mut buf);
        let want: Vec<(f64, f64)> = buf.iter().map(|z| (z.re, z.im)).collect();

        macro_rules! single {
            ($label:expr, $planner:expr) => {{
            let label = $label;
            let plan = $planner.plan_single(n, Direction::Forward);
            let mut aos = signal.clone();
            plan.execute(&mut aos, &mut plan.make_scratch());
            let got: Vec<(f64, f64)> = aos.iter().map(|z| (z.re as f64, z.im as f64)).collect();
            let (rms, max) = error_in_model_units(&got, &want, f32::EPSILON as f64);
            eprintln!("accuracy single f32 2^{pow} {label}: rms {rms:.3}, max {max:.3} (x sqrt(log2 N) eps)");
            }};
        }
        single!("flat", Planner::<f32>::new());
        single!("compact", Planner::<f32>::with_policy::<CompactFft>());
    }
}

/// Two-level (compact) twiddle tables vs flat, same run: batched f32/f64, single f32, plan
/// time, and table memory (printed). RustFFT for reference.
fn bench_twiddle_storage(c: &mut Criterion) {
    use rustfft::num_complex::Complex64;
    use thermite_fft::TwiddleStorage;

    // Runs only when a filter names these groups (`tw_`): the setup allocates GBs and the
    // accuracy report takes seconds, which an unrelated filtered run should not pay.
    if !std::env::args().any(|a| a.contains("tw_")) {
        return;
    }
    report_twiddle_accuracy();

    macro_rules! batched {
        ($E:ty, $RC:ty, $group:literal) => {{
            let lanes = Planner::<$E>::new().lanes();
            let mut group = c.benchmark_group($group);

            for pow in [12usize, 14, 16, 18, 20, 22] {
                let n = 1usize << pow;
                group.throughput(Throughput::Elements((n * lanes) as u64));
                group.sample_size(if pow >= 20 { 10 } else { 30 });

                macro_rules! one {
                    ($label:expr, $plan:expr) => {{
                    let label = $label;
                    let plan = $plan;
                    let entries = plan_twiddle_entries(&plan);
                    eprintln!(
                        "memory {} 2^{pow} {label}: {entries} twiddle entries, {} bytes",
                        $group,
                        entries * size_of::<TComplex<$E>>()
                    );

                    let mut data = filled(&plan, plan.make_buffer(1), |i| {
                        let (re, im) = signal_value(i, 0);
                        TComplex::new(re as $E, im as $E)
                    });
                    let mut scratch = plan.make_scratch();

                    group.bench_with_input(BenchmarkId::new(label, pow), &n, |b, _| {
                        b.iter(|| plan.execute_batched(black_box(&mut data), black_box(&mut scratch)));
                    });
                    }};
                }
                for (label, policy) in twiddle_variants() {
                    match policy {
                        None => one!(label, Planner::<$E>::new().plan_forward(n)),
                        Some(p) => one!(label, Planner::<$E>::with_policy::<CompactFft>().plan_two_level(n, Direction::Forward, p)),
                    }
                }

                let mut planner = FftPlanner::<$E>::new();
                let fft = planner.plan_fft_forward(n);
                let mut buffer: Vec<$RC> = (0..n * lanes)
                    .map(|i| {
                        let (re, im) = signal_value(i, 0);
                        <$RC>::new(re as $E, im as $E)
                    })
                    .collect();
                let mut rf_scratch = vec![<$RC>::new(0.0, 0.0); fft.get_inplace_scratch_len()];

                group.bench_with_input(BenchmarkId::new("rustfft", pow), &n, |b, _| {
                    b.iter(|| fft.process_with_scratch(black_box(&mut buffer), black_box(&mut rf_scratch)));
                });
            }
            group.finish();
        }};
    }

    batched!(f32, Complex32, "tw_batched_f32");
    batched!(f64, Complex64, "tw_batched_f64");

    // Single f32: flat vs compact vs RustFFT.
    {
        let mut group = c.benchmark_group("tw_single_f32");

        for pow in [16usize, 18, 20, 22] {
            let n = 1usize << pow;
            group.throughput(Throughput::Elements(n as u64));
            group.sample_size(if pow >= 20 { 10 } else { 30 });

            macro_rules! one {
                ($label:expr, $storage:expr, $planner:expr) => {{
                let (label, storage) = ($label, $storage);
                let plan = $planner.plan_single(n, Direction::Forward);
                let parts = thermite_fft::internals::algorithm::single::plan_with_storage::<f32>(
                    n,
                    plan.block_lanes(),
                    plan.block_lanes(),
                    Direction::Forward,
                    storage,
                );
                let entries = single_twiddle_entries(&parts);
                eprintln!("memory tw_single_f32 2^{pow} {label}: {entries} twiddle entries, {} bytes", entries * 8);

                let mut aos = AlignedComplex::<f32>::zeroed(n);
                for (i, z) in aos.iter_mut().enumerate() {
                    let (re, im) = signal_value(i, 0);
                    *z = TComplex::new(re as f32, im as f32);
                }
                let mut scratch = plan.make_scratch();

                group.bench_with_input(BenchmarkId::new(label, pow), &n, |b, _| {
                    b.iter(|| plan.execute(black_box(&mut aos), black_box(&mut scratch)));
                });
                }};
            }
            one!("flat", TwiddleStorage::Flat, Planner::<f32>::new());
            one!("compact", TwiddleStorage::Compact, Planner::<f32>::with_policy::<CompactFft>());

            let mut planner = FftPlanner::<f32>::new();
            let fft = planner.plan_fft_forward(n);
            let mut buffer: Vec<Complex32> = (0..n)
                .map(|i| {
                    let (re, im) = signal_value(i, 0);
                    Complex32::new(re as f32, im as f32)
                })
                .collect();
            let mut rf_scratch = vec![Complex32::new(0.0, 0.0); fft.get_inplace_scratch_len()];

            group.bench_with_input(BenchmarkId::new("rustfft", pow), &n, |b, _| {
                b.iter(|| fft.process_with_scratch(black_box(&mut buffer), black_box(&mut rf_scratch)));
            });
        }
        group.finish();
    }

    // Plan time.
    {
        let mut group = c.benchmark_group("tw_plan_f32");
        group.sample_size(10);

        for pow in [16usize, 20, 24] {
            let n = 1usize << pow;

            macro_rules! one {
                ($label:expr, $planner:expr) => {{
                let label = $label;
                let planner = $planner;

                group.bench_with_input(BenchmarkId::new(format!("batched-{label}"), pow), &n, |b, &n| {
                    b.iter(|| black_box(planner.plan(black_box(n), Direction::Forward)));
                });
                group.bench_with_input(BenchmarkId::new(format!("single-{label}"), pow), &n, |b, &n| {
                    b.iter(|| black_box(planner.plan_single(black_box(n), Direction::Forward)));
                });
                }};
            }
            one!("flat", Planner::<f32>::new());
            one!("compact", Planner::<f32>::with_policy::<CompactFft>());
        }
        group.finish();

        // f64 compact: the coarse residuals come from double-double with `compensated`.
        let mut group = c.benchmark_group("tw_plan_f64");
        group.sample_size(10);

        for pow in [16usize, 20, 24] {
            let n = 1usize << pow;
            let planner = Planner::<f64>::with_policy::<CompactFft>();

            group.bench_with_input(BenchmarkId::new("batched-compact", pow), &n, |b, &n| {
                b.iter(|| black_box(planner.plan(black_box(n), Direction::Forward)));
            });
            group.bench_with_input(BenchmarkId::new("single-compact", pow), &n, |b, &n| {
                b.iter(|| black_box(planner.plan_single(black_box(n), Direction::Forward)));
            });
        }
        group.finish();
    }
}
