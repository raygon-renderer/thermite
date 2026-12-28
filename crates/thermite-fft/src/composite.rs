//! Composite element types: the same kernel, at a different `C`.
//!
//! There is no code here that the FFT kernels know about. The driver
//! bounds on `ComplexVector` and nothing else, so instantiating it at
//! `Complex<Dual<V, K>>` is not an _adaptation_ of the FFT. It is the same
//! monomorphization machinery that produces the `f32` path, pointed at a different
//! type. All this module supplies is the `FftReal` impl that says
//! what a twiddle _is_ for these scalars.
//!
//! That is the whole thesis of the crate, so it is worth being precise about what it
//! buys:
//!
//! | `C` | What you get |
//! |---|---|
//! | `Complex<Vector<f32>>` | LANES independent FFTs at once (the batched mode) |
//! | `Complex<Dual<Vector<f32>, K>>` | LANES _differentiable_ FFTs at once, value and gradient |
//! | `Complex<Compensated<Vector<f64>>>` | LANES double-double FFTs, the accuracy oracle |
//!
//! # Why the FFT differentiates for free
//!
//! The DFT is **linear**: `X_j = sum_k x_k e^{-2 pi i jk / N}`, with the twiddles as
//! _constants_. Differentiating with respect to any input therefore commutes with the
//! transform (`d/dt FFT(x(t)) = FFT(dx/dt)`), which is precisely what running the
//! kernel over dual numbers computes, since every twiddle enters as a constant (zero
//! dual part) and every butterfly is a linear combination.
//!
//! This is not a coincidence that happens to hold. It is the reason the composite
//! instantiation is _correct_ rather than merely _compiling_, and the test in this
//! module checks it against finite differences rather than trusting the argument.

#[cfg(feature = "dual")]
use thermite_complex::Complex;

#[cfg(feature = "dual")]
use crate::{Direction, FftPolicy, FftReal};

/// A twiddle is a **constant**, so its derivative is zero.
///
/// This one line is the entire mathematical content of the differentiable FFT. Every
/// other value in the transform is a linear combination of inputs and these
/// constants, so the dual parts propagate exactly the transform of the input's dual
/// parts (see the module docs).
#[cfg(feature = "dual")]
macro_rules! impl_dual {
    ($base:ty) => {
        impl<const N: usize> FftReal for thermite_dual::Dual<$base, N> {
            const EPSILON: f64 = <$base as FftReal>::EPSILON;

            #[inline]
            fn twiddle_p<P: FftPolicy>(index: usize, modulus: usize, dir: Direction) -> Complex<Self> {
                let w = <$base as FftReal>::twiddle_p::<P>(index, modulus, dir);

                // `constant` zeroes the dual parts: a twiddle carries no derivative.
                Complex::new(
                    thermite_dual::Dual::constant(w.re),
                    thermite_dual::Dual::constant(w.im),
                )
            }

            #[inline]
            fn twiddle_delta_p<P: FftPolicy>(index: usize, modulus: usize, dir: Direction) -> Complex<Self> {
                let d = <$base as FftReal>::twiddle_delta_p::<P>(index, modulus, dir);

                Complex::new(
                    thermite_dual::Dual::constant(d.re),
                    thermite_dual::Dual::constant(d.im),
                )
            }

            #[inline]
            fn twiddle_hi_lo_p<P: FftPolicy>(index: usize, modulus: usize, dir: Direction) -> (Complex<Self>, Complex<Self>) {
                let (h, l) = <$base as FftReal>::twiddle_hi_lo_p::<P>(index, modulus, dir);
                let c = thermite_dual::Dual::constant;

                (Complex::new(c(h.re), c(h.im)), Complex::new(c(l.re), c(l.im)))
            }

            #[inline(always)]
            fn from_f64(x: f64) -> Self {
                thermite_dual::Dual::constant(<$base as FftReal>::from_f64(x))
            }

            #[inline(always)]
            fn to_f64(self) -> f64 {
                <$base as FftReal>::to_f64(self.value())
            }
        }
    };
}

#[cfg(feature = "dual")]
impl_dual!(f32);
#[cfg(feature = "dual")]
impl_dual!(f64);

/// The accuracy oracle: an FFT carried in double-double arithmetic.
///
/// **The twiddles must be _generated_ in double-double, not splatted from an `f64`.**
/// A splat leaves the low word zero, which would give double-double _arithmetic_ over
/// double-_precision_ twiddles. Since twiddle error enters the transform
/// multiplicatively, the oracle would then be barely more accurate than the thing it
/// is supposed to audit. This impl is the reason the
/// [`FftReal::twiddle`](crate::FftReal::twiddle) hook exists at all, rather than a
/// plain `from_f64`.
///
/// The angle is honest end to end: the index is reduced modulo the modulus in integer
/// arithmetic, both operands are exactly representable in `f64`, and `TAU` comes from
/// `thermite-compensated`'s genuine (hi, lo) constant, so no step of forming
/// `2*pi*k/n` throws away the low word before `sin_cos` ever sees it.
#[cfg(feature = "compensated")]
mod compensated_impl {
    use thermite::math::TranscendentalMathWithPolicy;
    use thermite::prelude::*;

    use thermite_compensated::Compensated;
    use thermite_complex::Complex;

    use crate::{Direction, FftMathPolicy, FftPolicy, FftReal};

    /// A 1-lane double-double vector: the scalar `Compensated<f64>` is its element.
    type DoubleDouble = Compensated<Vector<f64>>;

    impl FftReal for Compensated<f64> {
        /// ~2^-106: the double-double unit roundoff.
        const EPSILON: f64 = f64::EPSILON * f64::EPSILON;

        #[inline]
        fn twiddle_p<P: FftPolicy>(index: usize, modulus: usize, dir: Direction) -> Complex<Self> {
            debug_assert!(modulus > 0);

            // Reduce in integers first (as everywhere else), then convert: both `k` and
            // `n` are exactly representable, so forming the angle costs no precision.
            let k = DoubleDouble::new(Vector::splat((index % modulus) as f64));
            let n = DoubleDouble::new(Vector::splat(modulus as f64));
            let sign = DoubleDouble::new(Vector::splat(dir.sign()));

            // In half-turns, `sincos_pi(2k/n)`: no rounded `pi` enters the angle at all, and
            // the quarter turns are exact.
            let t = sign * (k + k) / n;

            let (sin, cos) = TranscendentalMathWithPolicy::sincos_pi_p::<FftMathPolicy<P>>(t);

            Complex::new(cos.extract::<0>(), sin.extract::<0>())
        }

        #[inline]
        fn twiddle_delta_p<P: FftPolicy>(index: usize, modulus: usize, dir: Direction) -> Complex<Self> {
            let k = DoubleDouble::new(Vector::splat((index % modulus) as f64));
            let n = DoubleDouble::new(Vector::splat(modulus as f64));
            let sign = DoubleDouble::new(Vector::splat(dir.sign()));

            // Half angle `theta / 2 = pi * k / n`: `re = -2 sin^2(theta / 2)`, no cancellation.
            let (sh, _) = TranscendentalMathWithPolicy::sincos_pi_p::<FftMathPolicy<P>>(sign * k / n);
            let re = -(sh * sh + sh * sh);

            Complex::new(re.extract::<0>(), Self::twiddle_p::<P>(index, modulus, dir).im)
        }

        #[inline]
        fn twiddle_hi_lo_p<P: FftPolicy>(index: usize, modulus: usize, dir: Direction) -> (Complex<Self>, Complex<Self>) {
            let zero = Compensated::new(0.0);
            (Self::twiddle_p::<P>(index, modulus, dir), Complex::new(zero, zero))
        }

        #[inline(always)]
        fn from_f64(x: f64) -> Self {
            Compensated::new(x)
        }

        #[inline(always)]
        fn to_f64(self) -> f64 {
            self.value()
        }
    }
}

#[cfg(all(test, feature = "compensated"))]
mod compensated_tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use thermite::prelude::*;

    use thermite_compensated::Compensated;
    use thermite_complex::Complex;

    use crate::plan::{Planner, execute_generic};
    use crate::{Direction, FftReal, twiddles};

    type DD = Compensated<Vector<f64>>;
    type C = Complex<DD>;

    /// One double-double complex bin, kept unrounded as ((re_hi, re_lo), (im_hi, im_lo)).
    ///
    /// **Deliberately not collapsed to `f64`.** Folding `hi + lo` here would round the
    /// result to `f64` and throw away exactly the thing the oracle computed: at a
    /// roundtrip magnitude of `N * x`, that rounding alone is ~1e-13, which is *larger
    /// than the f64 FFT's total error* - so a test that collapses first measures its own
    /// final rounding and concludes, wrongly, that double-double bought nothing.
    type Bin = ((f64, f64), (f64, f64));

    /// An FFT carried in double-double, returned unrounded.
    fn fft_compensated(signal: &[Bin], dir: Direction) -> Vec<Bin> {
        let n = signal.len();

        let plan = Planner::<Compensated<f64>>::new().plan(n, dir);

        let dd = |(hi, lo): (f64, f64)| Compensated {
            value: Vector::splat(hi),
            error: Vector::splat(lo),
        };

        let mut data: Vec<C> = signal.iter().map(|&(re, im)| C::new(dd(re), dd(im))).collect();
        let mut scratch: Vec<C> = vec![C::new(DD::new(Vector::splat(0.0)), DD::new(Vector::splat(0.0))); n];

        execute_generic::<C>(&plan, &mut data, &mut scratch);

        data.iter()
            .map(|z| {
                (
                    (z.re.value().extract::<0>(), z.re.error.extract::<0>()),
                    (z.im.value().extract::<0>(), z.im.error.extract::<0>()),
                )
            })
            .collect()
    }

    /// A plain `f64` FFT, for comparison.
    fn fft_f64(signal: &[Complex<f64>], dir: Direction) -> Vec<Complex<f64>> {
        let n = signal.len();

        let plan = Planner::<f64>::new().plan(n, dir);

        type P = Complex<Vector<f64>>;

        let mut data: Vec<P> = signal
            .iter()
            .map(|z| P::new(Vector::splat(z.re), Vector::splat(z.im)))
            .collect();
        let mut scratch: Vec<P> = vec![P::new(Vector::splat(0.0), Vector::splat(0.0)); n];

        execute_generic::<P>(&plan, &mut data, &mut scratch);

        data.iter()
            .map(|z| Complex::new(z.re.extract::<0>(), z.im.extract::<0>()))
            .collect()
    }

    /// The twiddles must carry a NON-ZERO low word.
    ///
    /// This is the test that would catch the splat-an-f64 mistake, which compiles, runs,
    /// and produces plausible output while making the entire oracle pointless.
    #[test]
    fn twiddles_are_genuinely_double_double() {
        let mut nonzero_low_words = 0;

        for k in 1..64 {
            let w = <Compensated<f64> as FftReal>::twiddle(k, 64, Direction::Forward);

            // The f64-rounded value must agree with the plain f64 twiddle...
            let plain = twiddles::compute(k, 64, Direction::Forward);

            assert!(
                (w.re.value() - plain.re).abs() < 1e-15,
                "k={k}: hi word disagrees with the f64 twiddle"
            );
            assert!(
                (w.im.value() - plain.im).abs() < 1e-15,
                "k={k}: hi word disagrees with the f64 twiddle"
            );

            // ...but the low word must carry real information beyond it.
            if w.re.error != 0.0 || w.im.error != 0.0 {
                nonzero_low_words += 1;
            }
        }

        assert!(
            nonzero_low_words > 50,
            "only {nonzero_low_words}/63 twiddles carried a non-zero low word - they are being splatted from f64, \
             not generated in double-double, and the oracle is worthless"
        );
    }

    /// **The oracle's reason to exist.** The double-double FFT must be decisively more
    /// accurate than the `f64` FFT, measured against a truth neither of them computed.
    ///
    /// The truth is the roundtrip identity `ifft(fft(x)) == N * x`. `N` is a power of
    /// two, so `N * x` is _exactly_ representable in `f64` and the target carries no
    /// error of its own. Everything measured is the transform's.
    ///
    /// The double-double residual is formed as `(hi - want) + lo`, never
    /// `(hi + lo) - want`: `hi - want` is exact (the two are within a factor of two, so
    /// Sterbenz applies), and adding `lo` afterwards recovers the low word instead of
    /// rounding it away. Collapsing first fails this test even with a correct
    /// implementation.
    #[test]
    fn double_double_is_more_accurate_than_f64() {
        let n = 1024;

        let signal: Vec<Complex<f64>> = (0..n)
            .map(|i| Complex::new((i as f64 * 0.37).sin(), (i as f64 * 0.11).cos()))
            .collect();

        // f64 path.
        let f64_out = fft_f64(&fft_f64(&signal, Direction::Forward), Direction::Inverse);

        let f64_err: f64 = f64_out
            .iter()
            .zip(&signal)
            .map(|(g, s)| {
                let (want_re, want_im) = (s.re * n as f64, s.im * n as f64);

                ((g.re - want_re).powi(2) + (g.im - want_im).powi(2)).sqrt()
            })
            .sum::<f64>()
            / n as f64;

        // Double-double path, kept unrounded end to end.
        let lifted: Vec<Bin> = signal.iter().map(|z| ((z.re, 0.0), (z.im, 0.0))).collect();
        let dd_out = fft_compensated(&fft_compensated(&lifted, Direction::Forward), Direction::Inverse);

        let dd_err: f64 = dd_out
            .iter()
            .zip(&signal)
            .map(|(&((re_hi, re_lo), (im_hi, im_lo)), s)| {
                let (want_re, want_im) = (s.re * n as f64, s.im * n as f64);

                // (hi - want) is exact, then fold in the low word.
                let d_re = (re_hi - want_re) + re_lo;
                let d_im = (im_hi - want_im) + im_lo;

                (d_re.powi(2) + d_im.powi(2)).sqrt()
            })
            .sum::<f64>()
            / n as f64;

        assert!(
            dd_err < f64_err / 1e6,
            "the double-double FFT ({dd_err:e}) is not decisively more accurate than the f64 FFT ({f64_err:e}) - \
             the oracle is not earning its keep"
        );
    }

    /// The normalization factor carries its low word: `s N = 1` and `s^2 N = 1` far below `f64`
    /// rounding.
    #[test]
    fn normalization_keeps_the_low_word() {
        use crate::Normalization;
        use crate::plan::element_scale;

        let (one, n) = (Compensated::new(1.0f64), Compensated::new(1000.0f64));
        let u: Compensated<f64> = element_scale(Normalization::Unitary, 1000);
        let s: Compensated<f64> = element_scale(Normalization::Symmetric, 1000);
        assert!((u * n - one).value().abs() < 1e-29, "1/N");
        assert!((s * s * n - one).value().abs() < 1e-29, "1/sqrt(N)");
    }

    /// Mixed-radix and Bluestein plans keep double-double accuracy: the roundtrip
    /// `ifft(fft(x)) == N * x` holds far below f64 precision. The inputs are short dyadic
    /// fractions, so `N * x` is exact in `f64` and the target carries no error of its own.
    #[test]
    fn double_double_non_pow2_roundtrip() {
        for n in [3usize, 6, 7, 15, 60, 97, 100, 211, 343] {
            let signal: Vec<Bin> = (0..n)
                .map(|i| {
                    (
                        (((i * 37) % 101) as f64 / 64.0 - 0.75, 0.0),
                        (((i * 53) % 89) as f64 / 128.0 - 0.25, 0.0),
                    )
                })
                .collect();

            let fwd = Planner::<Compensated<f64>>::new().plan(n, Direction::Forward);
            let inv = Planner::<Compensated<f64>>::new().plan(n, Direction::Inverse);

            let dd = |(hi, lo): (f64, f64)| Compensated {
                value: Vector::splat(hi),
                error: Vector::splat(lo),
            };
            let zero = C::new(DD::new(Vector::splat(0.0)), DD::new(Vector::splat(0.0)));

            let mut data: Vec<C> = signal.iter().map(|&(re, im)| C::new(dd(re), dd(im))).collect();
            let mut scratch: Vec<C> = vec![zero; fwd.scratch_blocks().max(inv.scratch_blocks())];

            execute_generic::<C>(&fwd, &mut data, &mut scratch);
            execute_generic::<C>(&inv, &mut data, &mut scratch);

            let mut worst = 0.0f64;
            for (z, s) in data.iter().zip(&signal) {
                let (want_re, want_im) = (s.0.0 * n as f64, s.1.0 * n as f64);
                let d_re = (z.re.value().extract::<0>() - want_re) + z.re.error.extract::<0>();
                let d_im = (z.im.value().extract::<0>() - want_im) + z.im.error.extract::<0>();
                worst = worst.max(d_re.abs()).max(d_im.abs());
            }

            assert!(worst < 1e-26 * (n * n) as f64, "N={n}: double-double roundtrip error {worst:e}");
        }
    }
}

#[cfg(all(test, feature = "dual"))]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use thermite::prelude::*;
    use thermite_complex::Complex;
    use thermite_dual::Dual;

    use crate::Direction;
    use crate::plan::{Planner, execute_generic};

    /// One dual component: d/dx.
    type D = Dual<Vector<f64>, 1>;
    type C = Complex<D>;

    /// Run an FFT whose inputs carry derivatives, and return (value, derivative) per bin.
    fn fft_dual(signal: &[(Complex<f64>, Complex<f64>)], dir: Direction) -> Vec<(Complex<f64>, Complex<f64>)> {
        let n = signal.len();

        let plan = Planner::<Dual<f64, 1>>::new().plan(n, dir);

        let mut data: Vec<C> = signal
            .iter()
            .map(|(value, deriv)| {
                C::new(
                    D::new(Vector::splat(value.re), [Vector::splat(deriv.re)]),
                    D::new(Vector::splat(value.im), [Vector::splat(deriv.im)]),
                )
            })
            .collect();

        let mut scratch: Vec<C> = vec![C::new(D::constant(Vector::splat(0.0)), D::constant(Vector::splat(0.0))); n];

        execute_generic::<C>(&plan, &mut data, &mut scratch);

        data.iter()
            .map(|z| {
                (
                    Complex::new(z.re.value().extract::<0>(), z.im.value().extract::<0>()),
                    Complex::new(z.re.gradient()[0].extract::<0>(), z.im.gradient()[0].extract::<0>()),
                )
            })
            .collect()
    }

    /// Plain `f64` FFT of a signal, for comparison.
    fn fft_plain(signal: &[Complex<f64>], dir: Direction) -> Vec<Complex<f64>> {
        let n = signal.len();

        let plan = Planner::<f64>::new().plan(n, dir);

        type P = Complex<Vector<f64>>;

        let mut data: Vec<P> = signal
            .iter()
            .map(|z| P::new(Vector::splat(z.re), Vector::splat(z.im)))
            .collect();
        let mut scratch: Vec<P> = vec![P::new(Vector::splat(0.0), Vector::splat(0.0)); n];

        execute_generic::<P>(&plan, &mut data, &mut scratch);

        data.iter()
            .map(|z| Complex::new(z.re.extract::<0>(), z.im.extract::<0>()))
            .collect()
    }

    /// The FFT is linear, so the dual part of `FFT(x + eps*dx)`
    /// must be exactly `FFT(dx)` - the transform of the derivative.
    ///
    /// Checked against an independently-computed plain FFT of `dx`, not against
    /// itself.
    #[test]
    fn fft_of_duals_is_the_dual_of_the_fft() {
        for k in 0..=8 {
            let n = 1usize << k;

            let signal: Vec<Complex<f64>> = (0..n)
                .map(|i| Complex::new((i as f64).sin(), (i as f64 * 0.7).cos()))
                .collect();
            let deriv: Vec<Complex<f64>> = (0..n)
                .map(|i| Complex::new((i as f64 * 1.3).cos(), (i as f64).sin()))
                .collect();

            let paired: Vec<_> = signal.iter().copied().zip(deriv.iter().copied()).collect();

            for dir in [Direction::Forward, Direction::Inverse] {
                let got = fft_dual(&paired, dir);

                let want_value = fft_plain(&signal, dir);
                let want_deriv = fft_plain(&deriv, dir);

                for (bin, (value, gradient)) in got.iter().enumerate() {
                    let tol = 1e-9 * (n as f64);

                    assert!(
                        (value.re - want_value[bin].re).abs() < tol && (value.im - want_value[bin].im).abs() < tol,
                        "N={n} {dir:?} bin {bin}: value diverged from the plain FFT"
                    );

                    // The point of the whole exercise: the gradient is the FFT of the
                    // derivative, for free, from the same kernel source.
                    assert!(
                        (gradient.re - want_deriv[bin].re).abs() < tol
                            && (gradient.im - want_deriv[bin].im).abs() < tol,
                        "N={n} {dir:?} bin {bin}: gradient is not the FFT of the derivative\n  got  {gradient:?}\n  want {:?}",
                        want_deriv[bin]
                    );
                }
            }
        }
    }

    /// And check it the empirical way too, against a finite difference, so the test
    /// does not merely restate the linearity argument it is supposed to verify.
    #[test]
    fn gradient_matches_a_finite_difference() {
        let n = 16;
        let h = 1e-6;

        // x(t) = base + t * dir, differentiated at t = 0.
        let base: Vec<Complex<f64>> = (0..n)
            .map(|i| Complex::new((i as f64 * 0.3).sin(), (i as f64 * 0.1).cos()))
            .collect();
        let dir_v: Vec<Complex<f64>> = (0..n).map(|i| Complex::new((i as f64 * 0.9).cos(), 0.0)).collect();

        let paired: Vec<_> = base.iter().copied().zip(dir_v.iter().copied()).collect();
        let ad = fft_dual(&paired, Direction::Forward);

        let bumped: Vec<Complex<f64>> = base
            .iter()
            .zip(&dir_v)
            .map(|(b, d)| Complex::new(b.re + h * d.re, b.im + h * d.im))
            .collect();

        let f0 = fft_plain(&base, Direction::Forward);
        let f1 = fft_plain(&bumped, Direction::Forward);

        for bin in 0..n {
            let fd_re = (f1[bin].re - f0[bin].re) / h;
            let fd_im = (f1[bin].im - f0[bin].im) / h;

            // Finite differences are only good to ~sqrt(eps). This is a sanity check on
            // the autodiff, not a precision claim about the finite difference.
            assert!(
                (ad[bin].1.re - fd_re).abs() < 1e-4,
                "bin {bin}: d(re) autodiff {} vs finite-difference {fd_re}",
                ad[bin].1.re
            );
            assert!(
                (ad[bin].1.im - fd_im).abs() < 1e-4,
                "bin {bin}: d(im) autodiff {} vs finite-difference {fd_im}",
                ad[bin].1.im
            );
        }
    }

    /// Mixed-radix and Bluestein plans at `Dual`: value and gradient against the naive DFT
    /// of the value and of the derivative.
    #[test]
    fn dual_non_pow2_matches_the_naive_dft() {
        for n in [3usize, 5, 6, 7, 12, 15, 30, 49, 60, 97, 100, 210, 211] {
            let plan_f = Planner::<Dual<f64, 1>>::new().plan(n, Direction::Forward);
            let plan_i = Planner::<Dual<f64, 1>>::new().plan(n, Direction::Inverse);

            let value: Vec<(f64, f64)> = (0..n).map(|i| ((i as f64).sin(), (i as f64 * 0.7).cos())).collect();
            let deriv: Vec<(f64, f64)> = (0..n).map(|i| ((i as f64 * 1.3).cos(), (i as f64).sin())).collect();

            for (plan, dir) in [(&plan_f, Direction::Forward), (&plan_i, Direction::Inverse)] {
                let mut data: Vec<C> = value
                    .iter()
                    .zip(&deriv)
                    .map(|(v, d)| {
                        C::new(
                            D::new(Vector::splat(v.0), [Vector::splat(d.0)]),
                            D::new(Vector::splat(v.1), [Vector::splat(d.1)]),
                        )
                    })
                    .collect();
                let mut scratch: Vec<C> =
                    vec![C::new(D::constant(Vector::splat(0.0)), D::constant(Vector::splat(0.0))); plan.scratch_blocks()];

                execute_generic::<C>(plan, &mut data, &mut scratch);

                let split = |x: &[(f64, f64)]| -> (Vec<f64>, Vec<f64>) { x.iter().copied().unzip() };
                let (vr, vi) = split(&value);
                let (dr, di) = split(&deriv);
                let (wvr, wvi) = crate::scalar_ref::naive_dft(&vr, &vi, dir);
                let (wdr, wdi) = crate::scalar_ref::naive_dft(&dr, &di, dir);

                let tol = 1e-12 * n as f64;
                for (k, z) in data.iter().enumerate() {
                    let (gvr, gvi) = (z.re.value().extract::<0>(), z.im.value().extract::<0>());
                    let (gdr, gdi) = (z.re.gradient()[0].extract::<0>(), z.im.gradient()[0].extract::<0>());

                    assert!(
                        (gvr - wvr[k]).abs() < tol && (gvi - wvi[k]).abs() < tol,
                        "N={n} {dir:?} bin {k}: value"
                    );
                    assert!(
                        (gdr - wdr[k]).abs() < tol && (gdi - wdi[k]).abs() < tol,
                        "N={n} {dir:?} bin {k}: gradient"
                    );
                }
            }
        }
    }
}
