//! Shared helpers for the thermite-fft test binaries: oracles, tolerances, and the dispatched
//! kernel wrappers.
//!
//! Kernel entry points for explicit-type checks go through `#[dispatch(C, outline)]` wrappers
//! here. A plain generic test fn compiles at the baseline ISA, so it would run (and LLVM would
//! grind through) a featureless copy of each kernel. The wrappers give one out-of-line copy per
//! type instead, compiled with that type's own target features, as the library itself runs it.

#![allow(dead_code)]

use rand::prelude::*;
use rand::rngs::StdRng;

use thermite_complex::Complex;
use thermite_complex::prelude::ComplexVector;

use thermite_fft::internals::algorithm::single::{AosComplex, SingleParts};
use thermite_fft::internals::plan::{Node, root_of};
use thermite_fft::internals::scalar_ref::naive_dft;
use thermite_fft::{AlignedComplex, Direction, FftReal, Planner, RealElement, execute_generic};

/// Tolerance from the error model, not from taste: RMS relative error for an
/// accurate-twiddle Stockham grows like `sqrt(log2 N) * eps`. The generous constant
/// absorbs the `O(N)` accumulation in the naive DFT it is compared against, and the
/// fact that the SIMD path and the oracle round differently (FMA vs not).
pub fn tol<E: FftReal>(n: usize) -> f64 {
    let log2 = (usize::BITS - n.leading_zeros()) as f64;

    128.0 * log2.sqrt() * <E as FftReal>::EPSILON * (n as f64)
}

pub fn random_signal(n: usize, rng: &mut StdRng) -> Vec<Complex<f64>> {
    (0..n)
        .map(|_| Complex::new(rng.random_range(-1.0..1.0), rng.random_range(-1.0..1.0)))
        .collect()
}

pub fn to_split(signal: &[Complex<f64>]) -> (Vec<f64>, Vec<f64>) {
    (
        signal.iter().map(|z| z.re).collect(),
        signal.iter().map(|z| z.im).collect(),
    )
}

/// The oracle's answer for one transform.
pub fn oracle(signal: &[Complex<f64>], dir: Direction) -> Vec<Complex<f64>> {
    let (re, im) = to_split(signal);
    let (out_re, out_im) = naive_dft(&re, &im, dir);

    out_re
        .iter()
        .zip(&out_im)
        .map(|(&re, &im)| Complex::new(re, im))
        .collect()
}

/// Every length 1..=200, plus larger composites and primes. Lengths past [`NAIVE_MAX`] are
/// checked against RustFFT at f64 instead of the naive DFT.
pub fn non_pow2_sizes() -> Vec<usize> {
    let mut sizes: Vec<usize> = (1..=200).collect();
    sizes.extend([
        210, 243, 289, 343, 360, 384, 625, 768, 1000, 1009, 2187, 2401, 4095, 6000, 10007, 12288,
        // Prime body stages 17..31 (ascending odd factors put the smaller prime first).
        280, 323, 361, 385, 437, 529, 667, 841, 899, 961,
    ]);
    sizes
}

pub const NAIVE_MAX: usize = 1200;

/// The reference spectrum: naive DFT for small `N`, RustFFT at f64 above.
pub fn reference(signal: &[Complex<f64>], dir: Direction) -> Vec<Complex<f64>> {
    if signal.len() <= NAIVE_MAX {
        return oracle(signal, dir);
    }

    use rustfft::FftPlanner;
    use rustfft::num_complex::Complex64;

    let mut planner = FftPlanner::<f64>::new();
    let fft = match dir {
        Direction::Forward => planner.plan_fft_forward(signal.len()),
        Direction::Inverse => planner.plan_fft_inverse(signal.len()),
    };
    let mut buf: Vec<Complex64> = signal.iter().map(|z| Complex64::new(z.re, z.im)).collect();
    fft.process(&mut buf);
    buf.iter().map(|z| Complex::new(z.re, z.im)).collect()
}

pub fn assert_close(got: &[Complex<f64>], want: &[Complex<f64>], tol: f64, what: &str) {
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

#[thermite::dispatch(C, outline)]
pub fn exec_generic<C>(plan: &thermite_fft::Plan<RealElement<C>>, data: &mut [C], scratch: &mut [C])
where
    C: ComplexVector,
    RealElement<C>: FftReal,
{
    execute_generic::<C>(plan, data, scratch);
}

/// [`exec_generic`] for a [`thermite_fft::CompactFft`] plan.
#[thermite::dispatch(C, outline)]
pub fn exec_generic_compact<C>(
    plan: &thermite_fft::Plan<RealElement<C>, thermite_fft::CompactFft>,
    data: &mut [C],
    scratch: &mut [C],
) where
    C: ComplexVector,
    RealElement<C>: FftReal,
{
    thermite_fft::execute_generic_p::<C, thermite_fft::CompactFft>(plan, data, scratch);
}

/// [`exec_single`] for parts planned under [`thermite_fft::CompactFft`].
#[thermite::dispatch(C, outline)]
pub fn exec_single_compact<C>(
    parts: &SingleParts<RealElement<C>>,
    aos: &mut [Complex<RealElement<C>>],
    work: &mut [C],
    scratch: &mut [C],
    dir: Direction,
) where
    C: AosComplex,
    RealElement<C>: FftReal,
{
    thermite_fft::internals::algorithm::single::execute_p::<C, thermite_fft::CompactFft>(parts, aos, work, scratch, dir);
}

#[thermite::dispatch(C, outline)]
pub fn exec_single<C>(
    parts: &SingleParts<RealElement<C>>,
    aos: &mut [Complex<RealElement<C>>],
    work: &mut [C],
    scratch: &mut [C],
    dir: Direction,
) where
    C: AosComplex,
    RealElement<C>: FftReal,
{
    thermite_fft::internals::algorithm::single::execute::<C>(parts, aos, work, scratch, dir);
}

/// [`exec_single`] out of place, through `single::execute_raw`.
#[thermite::dispatch(C, outline)]
pub fn exec_single_to<C>(
    parts: &SingleParts<RealElement<C>>,
    src: &[Complex<RealElement<C>>],
    dst: &mut [Complex<RealElement<C>>],
    work: &mut [C],
    scratch: &mut [C],
    dir: Direction,
) where
    C: AosComplex,
    RealElement<C>: FftReal,
{
    assert!(src.len() == parts.len && dst.len() == parts.len);
    // SAFETY: two distinct borrows of the planned length.
    unsafe {
        thermite_fft::internals::algorithm::single::execute_raw::<C>(parts, src.as_ptr(), dst.as_mut_ptr(), work, scratch, dir, false)
    };
}

/// Run the generic driver at an explicit complex vector type `C`, one transform per
/// lane, and return lane `lane`'s output.
///
/// This bypasses `dispatch_dyn!` on purpose: it is how the suite reaches backends and
/// widths the host machine's dispatcher would never select on its own.
///
/// `#[inline(never)]`: each instantiation stays its own function. Inlined, every backend and
/// width's whole Stockham driver lands in one test function, and LLVM's time on that one
/// function goes superlinear (10+ minute builds).
///
/// With `two_pass = Some(in_place)`, the batched two-pass kernel runs a forced plan instead,
/// in place or out of place.
#[inline(never)]
pub fn run_generic_with<C>(signals: &[Vec<Complex<f64>>], dir: Direction, two_pass: Option<bool>) -> Vec<Vec<Complex<f64>>>
where
    C: ComplexVector,
    RealElement<C>: FftReal,
{
    let lanes = C::LANES;
    let n = signals[0].len();

    assert_eq!(signals.len(), lanes);

    let e = |x: f64| RealElement::<C>::from_f64(x);

    let plan = Planner::<RealElement<C>>::new()
        .plan(n, dir)
        .__with_batched_two_pass(two_pass.is_some())
        .__with_batched_in_place(two_pass == Some(true));

    // Pack lane-major by hand: a block is [re_0 .. re_{L-1}, im_0 .. im_{L-1}].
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

    if let Some(in_place) = two_pass {
        let Node::Stockham { two_pass: Some(tp), .. } = root_of(&plan) else {
            panic!("N={n}: no forced two-pass plan");
        };
        assert_eq!(tp.in_place_at(n * size_of::<C>()), in_place, "N={n}: in-place form not as forced");
        let input = data.clone();
        thermite_fft::internals::algorithm::twopass::execute_lane_major::<C>(
            tp,
            data.as_blocks_mut::<C>(),
            scratch.as_blocks_mut::<C>(),
            None,
        );

        // Out of place (input untouched) and destroying (scratch is only the strips): both
        // bit-identical to the in-place run.
        let mut out = AlignedComplex::<RealElement<C>>::zeroed(n * lanes);
        thermite_fft::internals::algorithm::twopass::execute_lane_major_to::<C>(
            tp,
            input.as_blocks::<C>(),
            out.as_blocks_mut::<C>(),
            scratch.as_blocks_mut::<C>(),
            None,
        );
        assert!(*out == *data, "N={n}: out-of-place two-pass differs from in place");

        let mut src = input.clone();
        let mut out = AlignedComplex::<RealElement<C>>::zeroed(n * lanes);
        let mut strips = AlignedComplex::<RealElement<C>>::zeroed(tp.extra_blocks() * lanes);
        thermite_fft::internals::algorithm::twopass::execute_lane_major_destroying::<C>(
            tp,
            src.as_blocks_mut::<C>(),
            out.as_blocks_mut::<C>(),
            strips.as_blocks_mut::<C>(),
            None,
        );
        assert!(*out == *data, "N={n}: destroying two-pass differs from in place");
    } else {
        exec_generic::<C>(&plan, data.as_blocks_mut::<C>(), scratch.as_blocks_mut::<C>());
    }

    let scalars = data.as_scalars();

    (0..lanes)
        .map(|lane| {
            (0..n)
                .map(|bin| {
                    Complex::new(
                        scalars[bin * 2 * lanes + lane].to_f64(),
                        scalars[bin * 2 * lanes + lanes + lane].to_f64(),
                    )
                })
                .collect()
        })
        .collect()
}

/// [`run_generic_with`] with scratch sized from the plan's `scratch_blocks` (a Bluestein plan
/// needs more than `N`).
#[inline(never)]
pub fn run_generic_any<C>(signals: &[Vec<Complex<f64>>], dir: Direction) -> Vec<Vec<Complex<f64>>>
where
    C: ComplexVector,
    RealElement<C>: FftReal,
{
    let lanes = C::LANES;
    let n = signals[0].len();
    let e = |x: f64| RealElement::<C>::from_f64(x);

    let plan = Planner::<RealElement<C>>::new().plan(n, dir);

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

    exec_generic::<C>(&plan, data.as_blocks_mut::<C>(), scratch.as_blocks_mut::<C>());

    let scalars = data.as_scalars();
    (0..lanes)
        .map(|lane| {
            (0..n)
                .map(|bin| {
                    Complex::new(
                        scalars[bin * 2 * lanes + lane].to_f64(),
                        scalars[bin * 2 * lanes + lanes + lane].to_f64(),
                    )
                })
                .collect()
        })
        .collect()
}
