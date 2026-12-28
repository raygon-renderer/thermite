//! [`FftBackend`] over the `realfft` crate (RustFFT's real-input wrapper).

use alloc::sync::Arc;
use alloc::vec::Vec;

use realfft::num_complex::Complex;
use realfft::{ComplexToReal, FftNum, RealFftPlanner, RealToComplex};

use super::FftBackend;

/// A planned forward / inverse real FFT pair with its scratch, from `realfft`.
pub struct RealFft<T: FftNum> {
    forward: Arc<dyn RealToComplex<T>>,
    inverse: Arc<dyn ComplexToReal<T>>,
    input: Vec<T>,
    spectrum: Vec<Complex<T>>,
    scratch: Vec<Complex<T>>,
}

impl<T: FftNum> RealFft<T> {
    /// Plans both directions for length `len` (even).
    ///
    /// # Panics
    ///
    /// If `len` is zero or odd.
    pub fn new(len: usize) -> Self {
        assert!(
            len > 0 && len.is_multiple_of(2),
            "real FFT length must be even and nonzero"
        );
        let mut planner = RealFftPlanner::<T>::new();
        let forward = planner.plan_fft_forward(len);
        let inverse = planner.plan_fft_inverse(len);
        let scratch_len = forward.get_scratch_len().max(inverse.get_scratch_len());
        Self {
            input: forward.make_input_vec(),
            spectrum: forward.make_output_vec(),
            scratch: alloc::vec![Complex::new(T::zero(), T::zero()); scratch_len],
            forward,
            inverse,
        }
    }
}

impl<T: FftNum> FftBackend<T> for RealFft<T> {
    #[inline(always)]
    fn len(&self) -> usize {
        self.input.len()
    }

    fn forward(&mut self, input: &[T], re: &mut [T], im: &mut [T]) {
        // `realfft` uses its input as scratch, so transform a copy.
        self.input.copy_from_slice(input);
        self.forward
            .process_with_scratch(&mut self.input, &mut self.spectrum, &mut self.scratch)
            .expect("buffers sized by the plan");
        let bins = self.spectrum.len();
        let (re, im) = (&mut re[..bins], &mut im[..bins]);
        for k in 0..bins {
            re[k] = self.spectrum[k].re;
            im[k] = self.spectrum[k].im;
        }
    }

    fn inverse(&mut self, re: &[T], im: &[T], output: &mut [T]) {
        let bins = self.spectrum.len();
        let output = &mut output[..self.input.len()];
        let (re, im) = (&re[..bins], &im[..bins]);
        for k in 0..bins {
            self.spectrum[k] = Complex::new(re[k], im[k]);
        }
        // `realfft` rejects (but still transforms) nonzero DC / Nyquist imaginary parts.
        self.spectrum[0].im = T::zero();
        self.spectrum[bins - 1].im = T::zero();
        self.inverse
            .process_with_scratch(&mut self.spectrum, output, &mut self.scratch)
            .expect("buffers sized by the plan");
    }
}
