//! Multi-dimensional transforms against the N-D DFT by definition (separable naive DFT in
//! f64) and against row-column RustFFT at the larger shapes.
//!
//! Its own test binary so its instantiations do not add to the other suites' LLVM time.

use rand::prelude::*;
use rand::rngs::StdRng;

use thermite::backend::x86_v1::X86V1;
use thermite::backend::x86_v3::X86V3;
use thermite::prelude::*;
use thermite::simd::Simd;

use thermite_complex::Complex;

use thermite_fft::internals::scalar_ref::naive_dft;
use thermite_fft::{AosComplex, PlanNd, RealElement, execute_nd_generic};
use thermite_fft::{Direction, FftReal, Normalization, Planner};

/// The `sqrt(log2 N) * eps` error model, scaled by `N` for the naive oracle's accumulation
/// (the same model as `tests/common/mod.rs`).
fn tol<E: FftReal>(n: usize) -> f64 {
    let log2 = (usize::BITS - n.leading_zeros()) as f64;

    128.0 * log2.sqrt() * <E as FftReal>::EPSILON * (n as f64)
}

fn random_signal(n: usize, rng: &mut StdRng) -> Vec<Complex<f64>> {
    (0..n)
        .map(|_| Complex::new(rng.random_range(-1.0..1.0), rng.random_range(-1.0..1.0)))
        .collect()
}

fn oracle(signal: &[Complex<f64>], dir: Direction) -> Vec<Complex<f64>> {
    let re: Vec<f64> = signal.iter().map(|z| z.re).collect();
    let im: Vec<f64> = signal.iter().map(|z| z.im).collect();
    let (out_re, out_im) = naive_dft(&re, &im, dir);

    out_re.iter().zip(&out_im).map(|(&re, &im)| Complex::new(re, im)).collect()
}

fn assert_close(got: &[Complex<f64>], want: &[Complex<f64>], tol: f64, what: &str) {
    assert_eq!(got.len(), want.len());

    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let (d_re, d_im) = ((g.re - w.re).abs(), (g.im - w.im).abs());

        assert!(
            d_re <= tol && d_im <= tol,
            "{what}: element {i} of {} differs by ({d_re:e}, {d_im:e}) > {tol:e}\n  got      ({:e}, {:e})\n  expected ({:e}, {:e})",
            got.len(),
            g.re,
            g.im,
            w.re,
            w.im
        );
    }
}

/// The N-D DFT by definition: the naive 1-D DFT along every axis of a row-major array, in f64.
fn naive_dft_nd(data: &[Complex<f64>], dims: &[usize], dir: Direction) -> Vec<Complex<f64>> {
    let mut out = data.to_vec();
    let total = data.len();
    let mut stride = 1;

    for &len in dims.iter().rev() {
        let slab = len * stride;
        for o in 0..total / slab {
            for c in 0..stride {
                let line: Vec<Complex<f64>> = (0..len).map(|k| out[o * slab + c + k * stride]).collect();
                for (k, z) in oracle(&line, dir).into_iter().enumerate() {
                    out[o * slab + c + k * stride] = z;
                }
            }
        }
        stride *= len;
    }

    out
}

/// Row-column N-D DFT on RustFFT, in f64: an independent fast oracle for the larger shapes.
fn rustfft_nd(data: &[Complex<f64>], dims: &[usize], dir: Direction) -> Vec<Complex<f64>> {
    use rustfft::FftPlanner;
    use rustfft::num_complex::Complex64;

    let mut planner = FftPlanner::<f64>::new();
    let mut out: Vec<Complex64> = data.iter().map(|z| Complex64::new(z.re, z.im)).collect();
    let total = data.len();
    let mut stride = 1;

    for &len in dims.iter().rev() {
        let fft = match dir {
            Direction::Forward => planner.plan_fft_forward(len),
            Direction::Inverse => planner.plan_fft_inverse(len),
        };
        let slab = len * stride;
        let mut line = vec![Complex64::new(0.0, 0.0); len];
        for o in 0..total / slab {
            for c in 0..stride {
                for k in 0..len {
                    line[k] = out[o * slab + c + k * stride];
                }
                fft.process(&mut line);
                for k in 0..len {
                    out[o * slab + c + k * stride] = line[k];
                }
            }
        }
        stride *= len;
    }

    out.iter().map(|z| Complex::new(z.re, z.im)).collect()
}

/// Shapes covering: the strided column path, the gather fallback (trailing axes shorter
/// than a vector), length-1 axes, 3-D and 4-D, and rows below and above the single path's floor.
const ND_SHAPES: &[&[usize]] = &[
    &[4, 8],
    &[8, 4],
    &[2, 16],
    &[16, 2],
    &[16, 16],
    &[8, 64],
    &[64, 8],
    &[1, 8],
    &[8, 1],
    &[32, 1],
    &[1, 1],
    &[4, 4, 4],
    &[2, 8, 16],
    &[16, 2, 4],
    &[8, 1, 32],
    &[2, 2, 2, 8],
    // Non-power-of-two: mixed radix 3/5/7 axes, and prime axes (Bluestein) both as
    // contiguous rows and as strided columns.
    &[12, 10],
    &[9, 20],
    &[7, 9, 5],
    &[24, 6],
    &[13, 8],
    &[8, 13],
    &[97, 16],
    &[16, 97],
    &[3, 1, 11],
];

fn scaled(mut want: Vec<Complex<f64>>, norm: Normalization, total: usize) -> Vec<Complex<f64>> {
    let scale = match norm {
        Normalization::None => 1.0,
        Normalization::Unitary => 1.0 / total as f64,
        Normalization::Symmetric => 1.0 / (total as f64).sqrt(),
    };
    for z in &mut want {
        *z = Complex::new(z.re * scale, z.im * scale);
    }
    want
}

/// The dispatched f32 path over every shape, direction and normalization, both row strategies.
#[inline(never)]
fn check_dispatched_f32(batched_rows: bool, rng: &mut StdRng) {
    for &dims in ND_SHAPES {
        let total: usize = dims.iter().product();

        for dir in [Direction::Forward, Direction::Inverse] {
            for norm in [Normalization::None, Normalization::Unitary, Normalization::Symmetric] {
                let signal = random_signal(total, rng);
                let want = scaled(naive_dft_nd(&signal, dims, dir), norm, total);

                let plan = Planner::<f32>::new()
                    .plan_nd(dims, dir)
                    .with_normalization(norm)
                    .with_batched_rows(batched_rows);
                let mut data: Vec<Complex<f32>> = signal.iter().map(|z| Complex::new(z.re as f32, z.im as f32)).collect();
                plan.execute(&mut data, &mut plan.make_scratch());

                let got: Vec<Complex<f64>> = data.iter().map(|z| Complex::new(z.re as f64, z.im as f64)).collect();
                assert_close(&got, &want, tol::<f32>(total), &format!("f32 rows={batched_rows} {dims:?} {dir:?} {norm:?}"));
            }
        }
    }
}

/// As [`check_dispatched_f32`], at f64.
#[inline(never)]
fn check_dispatched_f64(batched_rows: bool, rng: &mut StdRng) {
    for &dims in ND_SHAPES {
        let total: usize = dims.iter().product();

        for dir in [Direction::Forward, Direction::Inverse] {
            for norm in [Normalization::None, Normalization::Unitary, Normalization::Symmetric] {
                let signal = random_signal(total, rng);
                let want = scaled(naive_dft_nd(&signal, dims, dir), norm, total);

                let plan = Planner::<f64>::new()
                    .plan_nd(dims, dir)
                    .with_normalization(norm)
                    .with_batched_rows(batched_rows);
                let mut data = signal.clone();
                plan.execute(&mut data, &mut plan.make_scratch());

                assert_close(&data, &want, tol::<f64>(total), &format!("f64 rows={batched_rows} {dims:?} {dir:?} {norm:?}"));
            }
        }
    }
}

#[test]
fn nd_matches_the_naive_dft() {
    let mut rng = StdRng::seed_from_u64(0xF17_2D01);

    for batched_rows in [true, false] {
        check_dispatched_f32(batched_rows, &mut rng);
        check_dispatched_f64(batched_rows, &mut rng);
    }
}

/// The executor at `C`, compiled with `C`'s own target features (a plain generic test fn
/// would build a featureless baseline copy of every kernel it reaches).
#[thermite::dispatch(C, outline)]
fn exec_nd<C>(
    plan: &PlanNd<RealElement<C>>,
    data: &mut [Complex<RealElement<C>>],
    with_rows: bool,
    work: &mut [C],
    scratch: &mut [C],
    temp: &mut [Complex<RealElement<C>>],
) where
    C: AosComplex,
    RealElement<C>: FftReal,
{
    execute_nd_generic::<C>(plan, data, with_rows, work, scratch, temp);
}

/// The plain-generic N-D executor at explicit backends and widths, rows included (so the
/// gather fallback carries the contiguous axis), against the naive N-D DFT. f32 only: the
/// plan comes from the f32 planner.
#[inline(never)]
fn check_nd_generic<C>(label: &str, rng: &mut StdRng)
where
    C: AosComplex,
    C::Real: GenericVector<Element = f32>,
{
    let lanes = C::LANES;

    for &dims in ND_SHAPES {
        let total: usize = dims.iter().product();
        let max_len = dims.iter().copied().max().unwrap();

        for dir in [Direction::Forward, Direction::Inverse] {
            let signal = random_signal(total, rng);
            let want = naive_dft_nd(&signal, dims, dir);

            let plan: PlanNd<f32> = Planner::<f32>::new().plan_nd(dims, dir);
            let mut data: Vec<Complex<f32>> = signal.iter().map(|z| Complex::new(z.re as f32, z.im as f32)).collect();
            // Sized for the dispatched lane count, a multiple of every width checked here.
            // Bluestein axes need more scratch than their length.
            let mut s = plan.make_scratch();
            assert!(s.work.len() >= max_len * lanes);

            exec_nd::<C>(
                &plan,
                &mut data,
                true,
                s.work.as_blocks_mut::<C>(),
                s.scratch.as_blocks_mut::<C>(),
                &mut s.temp,
            );

            let got: Vec<Complex<f64>> = data.iter().map(|z| Complex::new(z.re as f64, z.im as f64)).collect();
            assert_close(&got, &want, tol::<RealElement<C>>(total), &format!("{label} {dims:?} {dir:?}"));
        }
    }
}

#[test]
fn nd_generic_backends_match_the_naive_dft() {
    let mut rng = StdRng::seed_from_u64(0xF17_2D02);

    check_nd_generic::<Complex<Vector<f32>>>("scalar f32x1", &mut rng);
    check_nd_generic::<Complex<Vector<<X86V1 as Simd>::f32x4>>>("v1 f32x4", &mut rng);
    check_nd_generic::<Complex<Vector<<X86V3 as Simd>::f32x8>>>("v3 f32x8", &mut rng);
}

/// Larger shapes through the dispatched path against row-column RustFFT in f64.
#[test]
fn nd_matches_rustfft_row_column() {
    let mut rng = StdRng::seed_from_u64(0xF17_2D03);

    let shapes: &[&[usize]] = &[
        &[256, 256],
        &[64, 1024],
        &[1024, 32],
        &[32, 64, 16],
        &[4, 4096],
        &[360, 120],
        &[100, 3, 49],
        &[1009, 12],
    ];

    for &dims in shapes {
        let total: usize = dims.iter().product();

        for dir in [Direction::Forward, Direction::Inverse] {
            let signal = random_signal(total, &mut rng);
            let want = rustfft_nd(&signal, dims, dir);

            let plan = Planner::<f32>::new().plan_nd(dims, dir);
            let mut data: Vec<Complex<f32>> = signal.iter().map(|z| Complex::new(z.re as f32, z.im as f32)).collect();
            plan.execute(&mut data, &mut plan.make_scratch());
            let got: Vec<Complex<f64>> = data.iter().map(|z| Complex::new(z.re as f64, z.im as f64)).collect();
            assert_close(&got, &want, tol::<f32>(total), &format!("f32 {dims:?} {dir:?}"));

            let plan = Planner::<f64>::new().plan_nd(dims, dir);
            let mut data = signal.clone();
            plan.execute(&mut data, &mut plan.make_scratch());
            assert_close(&data, &want, tol::<f64>(total), &format!("f64 {dims:?} {dir:?}"));
        }
    }
}

/// Forward then unitary inverse returns the input.
#[test]
fn nd_roundtrip() {
    let mut rng = StdRng::seed_from_u64(0xF17_2D04);

    for dims in [&[128usize, 512][..], &[8, 16, 4][..], &[512, 2][..]] {
        let total: usize = dims.iter().product();
        let signal = random_signal(total, &mut rng);

        let fwd = Planner::<f64>::new().plan_nd(dims, Direction::Forward);
        let inv = Planner::<f64>::new()
            .plan_nd(dims, Direction::Inverse)
            .with_normalization(Normalization::Unitary);
        let mut scratch = fwd.make_scratch();

        let mut data = signal.clone();
        fwd.execute(&mut data, &mut scratch);
        inv.execute(&mut data, &mut scratch);

        assert_close(&data, &signal, 1e-12, &format!("roundtrip {dims:?}"));
    }
}

// ---- Real-input N-D ----

/// The half spectrum by definition: the full complex N-D DFT of the real signal, keeping
/// bins `0..=n/2` of the last axis.
fn real_oracle(signal: &[f64], dims: &[usize], big: bool) -> Vec<Complex<f64>> {
    let as_complex: Vec<Complex<f64>> = signal.iter().map(|&x| Complex::new(x, 0.0)).collect();
    let full = if big {
        rustfft_nd(&as_complex, dims, Direction::Forward)
    } else {
        naive_dft_nd(&as_complex, dims, Direction::Forward)
    };

    let n = dims[dims.len() - 1];
    full.chunks_exact(n).flat_map(|row| row[..=n / 2].iter().copied()).collect()
}

const REAL_SHAPES: &[&[usize]] = &[
    &[4, 8],
    &[8, 16],
    &[16, 8],
    &[1, 2],
    &[8, 2],
    &[3, 10],
    &[6, 12],
    &[13, 14],
    &[12, 20],
    &[2, 4, 6],
    &[5, 1, 8],
    &[4, 6, 16],
];

/// r2c against the oracle, and c2r of that spectrum back with unitary normalization.
#[inline(never)]
fn check_real_f32(dims: &[usize], big: bool, rng: &mut StdRng) {
    let total: usize = dims.iter().product();
    let signal: Vec<f64> = (0..total).map(|_| rng.random_range(-1.0..1.0)).collect();
    let want = real_oracle(&signal, dims, big);

    let fwd = Planner::<f32>::new().plan_real_nd(dims, Direction::Forward);
    let mut s = fwd.make_scratch();
    let x: Vec<f32> = signal.iter().map(|&v| v as f32).collect();
    let mut spec = vec![Complex::new(0.0f32, 0.0); fwd.spectrum_len()];
    fwd.execute_r2c(&x, &mut spec, &mut s);

    let got: Vec<Complex<f64>> = spec.iter().map(|z| Complex::new(z.re as f64, z.im as f64)).collect();
    assert_close(&got, &want, tol::<f32>(total), &format!("f32 r2c {dims:?}"));

    let inv = Planner::<f32>::new()
        .plan_real_nd(dims, Direction::Inverse)
        .with_normalization(Normalization::Unitary);
    let mut s = inv.make_scratch();
    let mut back = vec![0.0f32; total];
    inv.execute_c2r(&mut spec, &mut back, &mut s);

    let back: Vec<Complex<f64>> = back.iter().map(|&v| Complex::new(v as f64, 0.0)).collect();
    let orig: Vec<Complex<f64>> = signal.iter().map(|&v| Complex::new(v, 0.0)).collect();
    assert_close(&back, &orig, tol::<f32>(total) / total as f64 * 4.0, &format!("f32 c2r {dims:?}"));
}

/// As [`check_real_f32`], at f64.
#[inline(never)]
fn check_real_f64(dims: &[usize], big: bool, rng: &mut StdRng) {
    let total: usize = dims.iter().product();
    let signal: Vec<f64> = (0..total).map(|_| rng.random_range(-1.0..1.0)).collect();
    let want = real_oracle(&signal, dims, big);

    let fwd = Planner::<f64>::new().plan_real_nd(dims, Direction::Forward);
    let mut s = fwd.make_scratch();
    let mut spec = vec![Complex::new(0.0f64, 0.0); fwd.spectrum_len()];
    fwd.execute_r2c(&signal, &mut spec, &mut s);
    assert_close(&spec, &want, tol::<f64>(total), &format!("f64 r2c {dims:?}"));

    let inv = Planner::<f64>::new()
        .plan_real_nd(dims, Direction::Inverse)
        .with_normalization(Normalization::Unitary);
    let mut s = inv.make_scratch();
    let mut back = vec![0.0f64; total];
    inv.execute_c2r(&mut spec, &mut back, &mut s);

    let back: Vec<Complex<f64>> = back.iter().map(|&v| Complex::new(v, 0.0)).collect();
    let orig: Vec<Complex<f64>> = signal.iter().map(|&v| Complex::new(v, 0.0)).collect();
    assert_close(&back, &orig, 1e-12, &format!("f64 c2r {dims:?}"));
}

#[test]
fn real_nd_matches_the_oracle() {
    let mut rng = StdRng::seed_from_u64(0xF17_2D05);

    for &dims in REAL_SHAPES {
        check_real_f32(dims, false, &mut rng);
        check_real_f64(dims, false, &mut rng);
    }
    for dims in [&[128usize, 256][..], &[30, 40, 16][..], &[97, 34][..]] {
        check_real_f32(dims, true, &mut rng);
        check_real_f64(dims, true, &mut rng);
    }
}

// ---- Composite scalars through the generic constructor ----

#[cfg(feature = "compensated")]
#[test]
fn nd_compensated_matches_the_naive_dft() {
    use thermite_compensated::Compensated;

    type DD = Compensated<Vector<f64>>;
    type C = Complex<DD>;

    let mut rng = StdRng::seed_from_u64(0xF17_2D07);

    for dims in [&[4usize, 6][..], &[3, 8, 5][..], &[16, 13][..]] {
        let total: usize = dims.iter().product();

        for dir in [Direction::Forward, Direction::Inverse] {
            let signal = random_signal(total, &mut rng);
            let want = naive_dft_nd(&signal, dims, dir);

            let plan = Planner::<Compensated<f64>>::new().plan_nd_generic(dims, dir, C::LANES);
            let mut s = plan.make_scratch();

            let mut data: Vec<Complex<Compensated<f64>>> = signal
                .iter()
                .map(|z| Complex::new(Compensated::new(z.re), Compensated::new(z.im)))
                .collect();

            exec_nd::<C>(
                &plan,
                &mut data,
                true,
                s.work.as_blocks_mut::<C>(),
                s.scratch.as_blocks_mut::<C>(),
                &mut s.temp,
            );

            // The oracle is plain f64, so compare the double-double result at f64 tolerance.
            let got: Vec<Complex<f64>> = data.iter().map(|z| Complex::new(z.re.value(), z.im.value())).collect();
            assert_close(&got, &want, tol::<f64>(total), &format!("compensated {dims:?} {dir:?}"));
        }
    }
}

#[cfg(feature = "dual")]
#[test]
fn nd_dual_matches_the_naive_dft() {
    use thermite_dual::Dual;

    type D = Dual<Vector<f64>, 1>;
    type C = Complex<D>;

    let mut rng = StdRng::seed_from_u64(0xF17_2D06);

    for dims in [&[4usize, 6][..], &[3, 8, 5][..], &[16, 13][..]] {
        let total: usize = dims.iter().product();

        for dir in [Direction::Forward, Direction::Inverse] {
            let value = random_signal(total, &mut rng);
            let deriv = random_signal(total, &mut rng);
            let want_v = naive_dft_nd(&value, dims, dir);
            let want_d = naive_dft_nd(&deriv, dims, dir);

            let plan = Planner::<Dual<f64, 1>>::new().plan_nd_generic(dims, dir, C::LANES);
            let mut s = plan.make_scratch();

            let mut data: Vec<Complex<Dual<f64, 1>>> = value
                .iter()
                .zip(&deriv)
                .map(|(v, d)| Complex::new(Dual::new(v.re, [d.re]), Dual::new(v.im, [d.im])))
                .collect();

            exec_nd::<C>(
                &plan,
                &mut data,
                true,
                s.work.as_blocks_mut::<C>(),
                s.scratch.as_blocks_mut::<C>(),
                &mut s.temp,
            );

            let got_v: Vec<Complex<f64>> = data.iter().map(|z| Complex::new(z.re.value(), z.im.value())).collect();
            let got_d: Vec<Complex<f64>> =
                data.iter().map(|z| Complex::new(z.re.gradient()[0], z.im.gradient()[0])).collect();

            assert_close(&got_v, &want_v, tol::<f64>(total), &format!("dual value {dims:?} {dir:?}"));
            assert_close(&got_d, &want_d, tol::<f64>(total), &format!("dual gradient {dims:?} {dir:?}"));
        }
    }
}
