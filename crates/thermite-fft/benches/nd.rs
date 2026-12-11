//! Multi-dimensional transforms vs row-column RustFFT.
//!
//! RustFFT has no N-D API, so the baseline is the standard row-column construction a
//! RustFFT user writes: the contiguous axis in one `process_with_scratch` call, and every
//! other axis brought to the end by an out-of-place transpose of each `len x inner` slab
//! (the `transpose` crate, RustFFT's own dependency), transformed as rows, and transposed
//! back. Thermite runs the non-contiguous axes directly on strided lane-major strips, with
//! no transpose pass.

use criterion::{BenchmarkId, Criterion, Throughput};

use std::hint::black_box;
use std::sync::Arc;

use thermite_complex::Complex as TComplex;
use thermite_fft::{Direction, Planner};

use rustfft::num_complex::Complex as RComplex;
use rustfft::{Fft, FftNum, FftPlanner};

/// Row-column N-D forward FFT on RustFFT, in place in `data`.
fn rustfft_nd<T: FftNum>(
    data: &mut [RComplex<T>],
    dims: &[usize],
    ffts: &[Arc<dyn Fft<T>>],
    tmp: &mut [RComplex<T>],
    scratch: &mut [RComplex<T>],
) {
    let rank = dims.len();
    ffts[rank - 1].process_with_scratch(data, scratch);
    rustfft_leading_axes(data, dims, ffts, tmp, scratch);
}

/// Every axis but the last, by transpose / rows / transpose back.
fn rustfft_leading_axes<T: FftNum>(
    data: &mut [RComplex<T>],
    dims: &[usize],
    ffts: &[Arc<dyn Fft<T>>],
    tmp: &mut [RComplex<T>],
    scratch: &mut [RComplex<T>],
) {
    let rank = dims.len();
    let mut inner = dims[rank - 1];
    for a in (0..rank - 1).rev() {
        let len = dims[a];
        let slab = len * inner;

        for (src, t) in data.chunks_exact_mut(slab).zip(tmp.chunks_exact_mut(slab)) {
            transpose::transpose(src, t, inner, len);
            ffts[a].process_with_scratch(t, scratch);
            transpose::transpose(t, src, len, inner);
        }
        inner *= len;
    }
}

macro_rules! bench_shapes {
    ($group:expr, $E:ty, $shapes:expr) => {{
        let group = $group;

        for &dims in $shapes {
            let total: usize = dims.iter().product();
            let id = dims.iter().map(|d| d.to_string()).collect::<Vec<_>>().join("x");

            group.throughput(Throughput::Elements(total as u64));
            group.sample_size(if total >= 1 << 20 { 20 } else { 50 });

            let signal: Vec<($E, $E)> = (0..total)
                .map(|i| (((i * 7 + 3) % 17) as $E - 8.0, ((i * 5 + 1) % 13) as $E - 6.0))
                .collect();

            {
                let plan = Planner::<$E>::new().plan_nd(dims, Direction::Forward);
                let mut scratch = plan.make_scratch();
                let mut data: Vec<TComplex<$E>> = signal.iter().map(|&(re, im)| TComplex::new(re, im)).collect();

                group.bench_function(BenchmarkId::new("thermite-fft", &id), |b| {
                    b.iter(|| plan.execute(black_box(&mut data), &mut scratch));
                });

                // Rows as the lane-major batch (`Plan::execute_batched_aos`) instead.
                let plan = plan.with_batched_rows(true);
                group.bench_function(BenchmarkId::new("thermite-fft-batched-rows", &id), |b| {
                    b.iter(|| plan.execute(black_box(&mut data), &mut scratch));
                });

                // One single transform per row.
                let plan = plan.with_batched_rows(false);
                group.bench_function(BenchmarkId::new("thermite-fft-single-rows", &id), |b| {
                    b.iter(|| plan.execute(black_box(&mut data), &mut scratch));
                });

            }

            {
                let mut planner = FftPlanner::<$E>::new();
                let ffts: Vec<Arc<dyn Fft<$E>>> = dims.iter().map(|&d| planner.plan_fft_forward(d)).collect();
                let scratch_len = ffts.iter().map(|f| f.get_inplace_scratch_len()).max().unwrap_or(0);
                let mut scratch = vec![RComplex::new(0.0, 0.0); scratch_len];
                let mut data: Vec<RComplex<$E>> = signal.iter().map(|&(re, im)| RComplex::new(re, im)).collect();
                let mut tmp = vec![RComplex::new(0.0, 0.0); total];

                group.bench_function(BenchmarkId::new("rustfft-row-column", &id), |b| {
                    b.iter(|| rustfft_nd(black_box(&mut data), dims, &ffts, &mut tmp, &mut scratch));
                });
            }
        }
    }};
}

macro_rules! bench_real_shapes {
    ($group:expr, $E:ty, $shapes:expr) => {{
        let group = $group;

        for &dims in $shapes {
            let total: usize = dims.iter().product();
            let id = dims.iter().map(|d| d.to_string()).collect::<Vec<_>>().join("x");
            let n = dims[dims.len() - 1];
            let bins = n / 2 + 1;
            let mut cdims: Vec<usize> = dims.to_vec();
            *cdims.last_mut().unwrap() = bins;
            let spec_len = total / n * bins;

            group.throughput(Throughput::Elements(total as u64));
            group.sample_size(if total >= 1 << 20 { 20 } else { 50 });

            let signal: Vec<$E> = (0..total).map(|i| ((i * 7 + 3) % 17) as $E - 8.0).collect();

            {
                let plan = Planner::<$E>::new().plan_real_nd(dims, Direction::Forward);
                let mut scratch = plan.make_scratch();
                let mut spec = vec![TComplex::new(0.0 as $E, 0.0); spec_len];

                group.bench_function(BenchmarkId::new("thermite-fft", &id), |b| {
                    b.iter(|| plan.execute_r2c(black_box(&signal), &mut spec, &mut scratch));
                });

                // The row phase alone (the rest is the column passes).
                let rows = Planner::<$E>::new().plan_real_single(n, Direction::Forward);
                let mut rs = rows.make_scratch();
                group.bench_function(BenchmarkId::new("thermite-rows-only", &id), |b| {
                    b.iter(|| rows.execute_r2c_many(black_box(&signal), &mut spec, &mut rs));
                });
            }

            {
                let mut rplanner = realfft::RealFftPlanner::<$E>::new();
                let r2c = rplanner.plan_fft_forward(n);
                let mut scratch = r2c.make_scratch_vec();
                let mut row = vec![0.0 as $E; n];
                let mut spec = vec![RComplex::new(0.0, 0.0); spec_len];
                group.bench_function(BenchmarkId::new("realfft-rows-only", &id), |b| {
                    b.iter(|| {
                        for (x, y) in black_box(&signal).chunks_exact(n).zip(spec.chunks_exact_mut(bins)) {
                            row.copy_from_slice(x);
                            r2c.process_with_scratch(&mut row, y, &mut scratch).unwrap();
                        }
                    });
                });
            }

            // realfft rows (each row copied first: realfft clobbers its input, thermite does
            // not), then RustFFT row-column over the half-spectrum columns.
            {
                let mut rplanner = realfft::RealFftPlanner::<$E>::new();
                let r2c = rplanner.plan_fft_forward(n);
                let mut planner = FftPlanner::<$E>::new();
                let ffts: Vec<Arc<dyn Fft<$E>>> = cdims.iter().map(|&d| planner.plan_fft_forward(d)).collect();
                let scratch_len = ffts.iter().map(|f| f.get_inplace_scratch_len()).max().unwrap_or(0);
                let mut scratch = vec![RComplex::new(0.0, 0.0); scratch_len.max(r2c.get_scratch_len())];
                let mut row = vec![0.0 as $E; n];
                let mut spec = vec![RComplex::new(0.0, 0.0); spec_len];
                let mut tmp = vec![RComplex::new(0.0, 0.0); spec_len];

                group.bench_function(BenchmarkId::new("realfft-row-column", &id), |b| {
                    b.iter(|| {
                        for (x, y) in black_box(&signal).chunks_exact(n).zip(spec.chunks_exact_mut(bins)) {
                            row.copy_from_slice(x);
                            r2c.process_with_scratch(&mut row, y, &mut scratch).unwrap();
                        }
                        rustfft_leading_axes(&mut spec, &cdims, &ffts, &mut tmp, &mut scratch);
                    });
                });
            }
        }
    }};
}

const REAL_SHAPES_2D: &[&[usize]] = &[&[64, 64], &[256, 256], &[1024, 1024], &[360, 480]];
const REAL_SHAPES_3D: &[&[usize]] = &[&[64, 64, 64], &[128, 128, 128]];

const SHAPES_2D: &[&[usize]] = &[&[64, 64], &[256, 256], &[1024, 1024], &[512, 2048], &[360, 480]];
/// Axes with a prime factor: 13 and 31 (prime stages), 97 and 1009 (Bluestein).
const SHAPES_PRIME: &[&[usize]] = &[&[13, 128], &[128, 31], &[97, 96], &[96, 97], &[1009, 12], &[64, 1009]];
const SHAPES_3D: &[&[usize]] = &[&[32, 32, 32], &[64, 64, 64], &[128, 128, 128], &[60, 60, 60]];

pub fn bench_nd(c: &mut Criterion) {
    bench_shapes!(&mut c.benchmark_group("fft2d_f32"), f32, SHAPES_2D);
    bench_shapes!(&mut c.benchmark_group("fft2d_f64"), f64, SHAPES_2D);
    bench_shapes!(&mut c.benchmark_group("fft3d_f32"), f32, SHAPES_3D);
    bench_shapes!(&mut c.benchmark_group("fft3d_f64"), f64, SHAPES_3D);
    bench_shapes!(&mut c.benchmark_group("fft2d_prime_f32"), f32, SHAPES_PRIME);
    bench_shapes!(&mut c.benchmark_group("fft2d_prime_f64"), f64, SHAPES_PRIME);
    bench_real_shapes!(&mut c.benchmark_group("rfft2d_f32"), f32, REAL_SHAPES_2D);
    bench_real_shapes!(&mut c.benchmark_group("rfft2d_f64"), f64, REAL_SHAPES_2D);
    bench_real_shapes!(&mut c.benchmark_group("rfft3d_f32"), f32, REAL_SHAPES_3D);
    bench_real_shapes!(&mut c.benchmark_group("rfft3d_f64"), f64, REAL_SHAPES_3D);
}
