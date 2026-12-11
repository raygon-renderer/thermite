//! What plan construction costs a caller that does not keep its plan, and what the
//! [`Planner`] cache buys back. One f32 forward single transform per iteration:
//!
//! - `plan-every-call`: fresh planner, plan, scratch allocation, execute.
//! - `cached`: one long-lived planner, `cached_single` lookup, execute (scratch reused).
//! - `cached+arc`: as `cached`, also cloning the `Arc` out (two atomics).
//! - `cached+alloc`: as `cached`, with the scratch allocated per call too.
//! - `prebuilt`: a plan and scratch built once (the floor).
//! - RustFFT with a fresh `FftPlanner` per call, with a reused planner (`process`
//!   allocates its scratch), and prebuilt with reused scratch.

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};

use std::hint::black_box;

use thermite_complex::Complex;
use thermite_fft::{Direction, Normalization, Planner};

use rustfft::FftPlanner;
use rustfft::num_complex::Complex32;

const SIZES: [usize; 5] = [64, 256, 1024, 4096, 16384];

fn bench_plan_cache(c: &mut Criterion) {
    let mut group = c.benchmark_group("plan_cache_f32");

    for n in SIZES {
        group.throughput(Throughput::Elements(n as u64));

        let signal: Vec<Complex<f32>> = (0..n)
            .map(|i| Complex::new((i as f32 * 0.1).sin(), (i as f32 * 0.3).cos()))
            .collect();
        let mut aos = signal.clone();

        group.bench_with_input(BenchmarkId::new("plan-every-call", n), &n, |b, &n| {
            b.iter(|| {
                let plan = Planner::<f32>::new().plan_single(black_box(n), Direction::Forward);
                plan.execute(black_box(&mut aos), &mut plan.make_scratch());
            });
        });

        let mut planner = Planner::<f32>::new();
        let warm = planner.cached_single(n, Direction::Forward, Normalization::None).clone();
        let mut scratch = warm.make_scratch();

        group.bench_with_input(BenchmarkId::new("cached", n), &n, |b, &n| {
            b.iter(|| {
                let plan = planner.cached_single(black_box(n), Direction::Forward, Normalization::None);
                plan.execute(black_box(&mut aos), &mut scratch);
            });
        });

        group.bench_with_input(BenchmarkId::new("cached+arc", n), &n, |b, &n| {
            b.iter(|| {
                let plan = std::sync::Arc::clone(planner.cached_single(black_box(n), Direction::Forward, Normalization::None));
                plan.execute(black_box(&mut aos), &mut scratch);
            });
        });

        group.bench_with_input(BenchmarkId::new("cached+alloc", n), &n, |b, &n| {
            b.iter(|| {
                let plan = planner.cached_single(black_box(n), Direction::Forward, Normalization::None);
                plan.execute(black_box(&mut aos), &mut plan.make_scratch());
            });
        });

        group.bench_with_input(BenchmarkId::new("prebuilt", n), &n, |b, _| {
            b.iter(|| warm.execute(black_box(&mut aos), &mut scratch));
        });

        let mut buffer: Vec<Complex32> = signal.iter().map(|z| Complex32::new(z.re, z.im)).collect();

        group.bench_with_input(BenchmarkId::new("rustfft-fresh-planner", n), &n, |b, &n| {
            b.iter(|| {
                let fft = FftPlanner::<f32>::new().plan_fft_forward(black_box(n));
                fft.process(black_box(&mut buffer));
            });
        });

        let mut rf_planner = FftPlanner::<f32>::new();
        group.bench_with_input(BenchmarkId::new("rustfft-reused-planner", n), &n, |b, &n| {
            b.iter(|| {
                let fft = rf_planner.plan_fft_forward(black_box(n));
                fft.process(black_box(&mut buffer));
            });
        });

        let fft = rf_planner.plan_fft_forward(n);
        let mut rf_scratch = vec![Complex32::new(0.0, 0.0); fft.get_inplace_scratch_len()];
        group.bench_with_input(BenchmarkId::new("rustfft-prebuilt", n), &n, |b, _| {
            b.iter(|| fft.process_with_scratch(black_box(&mut buffer), &mut rf_scratch));
        });
    }

    group.finish();
}

criterion_group!(benches, bench_plan_cache);
criterion_main!(benches);
