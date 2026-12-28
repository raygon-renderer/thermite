//! [`FftBackend`] over `thermite-fft`'s fixed-length real transforms.

use alloc::boxed::Box;
use alloc::vec::Vec;

use thermite_complex::Complex;
use thermite_fft::{Direction, FixedRealElement, FixedRfft, FixedScratch};

use super::{FftBackend, FftBackendError};

/// A forward / inverse real FFT pair of compile-time length `2 H`, from `thermite-fft`'s
/// [`FixedRfft`] (`f32` or `f64`).
///
/// Only the kernels of this one length are compiled, where [`ThermiteFft`](super::ThermiteFft)
/// brings the planner and every kind of transform it can choose. A program that needs a few
/// lengths known up front gets a much smaller binary; one that needs any length takes
/// [`ThermiteFft`](super::ThermiteFft). Picking among several lengths at run time works through
/// `Box<dyn FftBackend<E>>`, which implements the trait too.
///
/// Plans and scratch live on the heap, so large lengths never pass through the stack.
pub struct ThermiteFixedFft<E: FixedRealElement, const H: usize> {
    forward: Box<FixedRfft<E, H>>,
    inverse: Box<FixedRfft<E, H>>,
    scratch: Box<FixedScratch<E, H>>,
    spectrum: Vec<Complex<E>>,
}

impl<E: FixedRealElement, const H: usize> ThermiteFixedFft<E, H> {
    /// Plans both directions for length `2 H`.
    #[must_use]
    pub fn new() -> Self {
        let zero = E::from_f64(0.0);
        Self {
            forward: FixedRfft::new_boxed(Direction::Forward),
            inverse: FixedRfft::new_boxed(Direction::Inverse),
            scratch: FixedScratch::new_boxed(),
            spectrum: alloc::vec![Complex { re: zero, im: zero }; H + 1],
        }
    }
}

impl<E: FixedRealElement, const H: usize> Default for ThermiteFixedFft<E, H> {
    fn default() -> Self {
        Self::new()
    }
}

impl<E: FixedRealElement, const H: usize> FftBackend<E> for ThermiteFixedFft<E, H> {
    #[inline(always)]
    fn len(&self) -> usize {
        2 * H
    }

    fn forward(&mut self, input: &[E], re: &mut [E], im: &mut [E]) {
        self.forward
            .process_r2c(input, &mut self.spectrum, Some(&mut self.scratch));
        let (re, im) = (&mut re[..H + 1], &mut im[..H + 1]);
        for ((re, im), bin) in re.iter_mut().zip(im.iter_mut()).zip(&self.spectrum) {
            *re = bin.re;
            *im = bin.im;
        }
    }

    fn inverse(&mut self, re: &[E], im: &[E], output: &mut [E]) {
        let (re, im) = (&re[..H + 1], &im[..H + 1]);
        for ((bin, &re), &im) in self.spectrum.iter_mut().zip(re).zip(im) {
            *bin = Complex { re, im };
        }
        // (c2r ignores the imaginary parts at DC and Nyquist)
        self.inverse
            .process_c2r(&self.spectrum, &mut output[..2 * H], Some(&mut self.scratch));
    }

    // Both `try_` forms check every length `process_r2c` / `process_c2r` assert before
    // touching anything, and each plan has the direction its call asserts.
    fn try_forward(&mut self, input: &[E], re: &mut [E], im: &mut [E]) -> Result<(), FftBackendError> {
        let (Some(re), Some(im)) = (re.get_mut(..H + 1), im.get_mut(..H + 1)) else {
            return Err(FftBackendError::Length);
        };
        if input.len() != 2 * H {
            return Err(FftBackendError::Length);
        }
        self.forward
            .process_r2c(input, &mut self.spectrum, Some(&mut self.scratch));
        for ((re, im), bin) in re.iter_mut().zip(im.iter_mut()).zip(&self.spectrum) {
            *re = bin.re;
            *im = bin.im;
        }
        Ok(())
    }

    fn try_inverse(&mut self, re: &[E], im: &[E], output: &mut [E]) -> Result<(), FftBackendError> {
        let (Some(re), Some(im), Some(output)) = (re.get(..H + 1), im.get(..H + 1), output.get_mut(..2 * H)) else {
            return Err(FftBackendError::Length);
        };
        for ((bin, &re), &im) in self.spectrum.iter_mut().zip(re).zip(im) {
            *bin = Complex { re, im };
        }
        self.inverse
            .process_c2r(&self.spectrum, output, Some(&mut self.scratch));
        Ok(())
    }
}
