//! `fixed::FixedFft` (f32, one signal, in place) against microfft's `cfft_N`, RustFFT, and
//! the heap `SinglePlan`, same run. Warm in-place buffers. Values grow across iterations,
//! which costs nothing on these paths.

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use std::hint::black_box;

use rustfft::FftPlanner;
use rustfft::num_complex::Complex32;
use thermite_complex::Complex;
use thermite_fft::fixed::{FixedFft, FixedScratch};
use thermite::backend::scalar::Scalar;
use thermite_fft::{Direction, Planner};

fn signal<const N: usize>() -> [Complex<f32>; N] {
    let mut x = [Complex { re: 0.0f32, im: 0.0 }; N];
    let mut i = 0;
    while i < N {
        x[i] = Complex { re: (i as f32 * 0.37).sin(), im: (i as f32 * 0.11).cos() };
        i += 1;
    }
    x
}

macro_rules! bench_sizes {
    ($($n:literal => $micro:ident),* $(,)?) => {
        fn bench_fixed(c: &mut Criterion) {
            let mut group = c.benchmark_group("fixed_f32");
            $(
                {
                    const N: usize = $n;
                    group.throughput(Throughput::Elements(N as u64));
                    let base = signal::<N>();

                    let plan = Box::new(FixedFft::<f32, N>::new(Direction::Forward));
                    let mut scratch = Box::new(FixedScratch::<f32, N>::new());
                    let mut x = Box::new(base);
                    group.bench_function(BenchmarkId::new("fixed", N), |b| {
                        b.iter(|| plan.process_with_scratch(black_box(&mut x), &mut scratch))
                    });

                    // The scalar backend, no SIMD: microfft's home turf. Criterion's closure has no
                    // target features, so only the baseline ISA applies, as for microfft.
                    let splan = Box::new(FixedFft::<f32, N>::new_for::<Scalar>(Direction::Forward));
                    let mut x = Box::new(base);
                    group.bench_function(BenchmarkId::new("fixed-scalar", N), |b| {
                        b.iter(|| splan.process_with::<Scalar>(black_box(&mut x), Some(&mut scratch)))
                    });

                    let mut x = Box::new(base);
                    group.bench_function(BenchmarkId::new("fixed-stack", N), |b| {
                        b.iter(|| plan.process(black_box(&mut x)))
                    });

                    let mut m: Box<[Complex32; N]> = Box::new([Complex32::new(0.0, 0.0); N]);
                    for (d, s) in m.iter_mut().zip(base.iter()) {
                        *d = Complex32::new(s.re, s.im);
                    }
                    group.bench_function(BenchmarkId::new("microfft", N), |b| {
                        b.iter(|| {
                            let _ = microfft::complex::$micro(black_box(&mut m));
                        })
                    });

                    let fft = FftPlanner::<f32>::new().plan_fft_forward(N);
                    let mut r: Vec<Complex32> = base.iter().map(|s| Complex32::new(s.re, s.im)).collect();
                    let mut rs = vec![Complex32::new(0.0, 0.0); fft.get_inplace_scratch_len()];
                    group.bench_function(BenchmarkId::new("rustfft", N), |b| {
                        b.iter(|| fft.process_with_scratch(black_box(&mut r), &mut rs))
                    });

                    let single = Planner::<f32>::new().plan_single(N, Direction::Forward);
                    let mut h = base.to_vec();
                    let mut hs = single.make_scratch();
                    group.bench_function(BenchmarkId::new("single-plan", N), |b| {
                        b.iter(|| single.execute(black_box(&mut h), &mut hs))
                    });
                }
            )*
            group.finish();
        }
    };
}

bench_sizes!(
    16 => cfft_16,
    32 => cfft_32,
    64 => cfft_64,
    128 => cfft_128,
    256 => cfft_256,
    512 => cfft_512,
    1024 => cfft_1024,
    2048 => cfft_2048,
    4096 => cfft_4096,
);

criterion_group!(benches, bench_fixed);


macro_rules! bench_real {
    ($($h:literal),* $(,)?) => {
        /// `FixedRfft` r2c against realfft's forward plan, f32.
        fn bench_fixed_real(c: &mut Criterion) {
            let mut group = c.benchmark_group("fixed_real_f32");
            $(
                {
                    const H: usize = $h;
                    let n = 2 * H;
                    group.throughput(Throughput::Elements(n as u64));
                    let input: Vec<f32> = (0..n).map(|i| (i as f32 * 0.37).sin()).collect();

                    let plan = thermite_fft::fixed::FixedRfft::<f32, H>::new(Direction::Forward);
                    let mut scratch = Box::new(FixedScratch::<f32, H>::new());
                    let mut out = vec![Complex { re: 0.0f32, im: 0.0 }; H + 1];
                    group.bench_function(BenchmarkId::new("fixed", n), |b| {
                        b.iter(|| plan.process_r2c(black_box(&input), &mut out, Some(&mut scratch)))
                    });

                    let r2c = realfft::RealFftPlanner::<f32>::new().plan_fft_forward(n);
                    let mut rin = input.clone();
                    let mut rout = r2c.make_output_vec();
                    let mut rs = r2c.make_scratch_vec();
                    group.bench_function(BenchmarkId::new("realfft", n), |b| {
                        b.iter(|| r2c.process_with_scratch(black_box(&mut rin), &mut rout, &mut rs).unwrap())
                    });
                }
            )*
            group.finish();
        }
    };
}

bench_real!(32, 128, 512, 2048);

criterion_group!(real, bench_fixed_real);
criterion_main!(benches, real);
