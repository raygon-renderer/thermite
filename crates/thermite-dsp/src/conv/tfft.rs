//! [`FftBackend`] over `thermite-fft`'s single-signal real transforms.

use alloc::vec::Vec;

use thermite_complex::Complex;
use thermite_fft::{AlignedComplex, Direction, Planner, RealSinglePlan};

use super::FftBackend;

/// A planned forward / inverse real FFT pair with its scratch, from `thermite-fft`
/// (`f32` or `f64`).
pub struct ThermiteFft<E: thermite_fft::FftReal> {
    forward: RealSinglePlan<E>,
    inverse: RealSinglePlan<E>,
    spectrum: Vec<Complex<E>>,
    scratch: AlignedComplex<E>,
}

macro_rules! impl_thermite_fft {
    ($E:ty) => {
        impl ThermiteFft<$E> {
            /// Plans both directions for length `len` (even, at least 2).
            ///
            /// # Panics
            ///
            /// If `len` is odd or less than 2.
            pub fn new(len: usize) -> Self {
                let planner = Planner::<$E>::new();
                let forward = planner.plan_real_single(len, Direction::Forward);
                let inverse = planner.plan_real_single(len, Direction::Inverse);
                let scratch = AlignedComplex::zeroed(forward.scratch_len().max(inverse.scratch_len()));
                Self {
                    forward,
                    inverse,
                    spectrum: alloc::vec![Complex::new(0.0, 0.0); len / 2 + 1],
                    scratch,
                }
            }
        }

        impl FftBackend<$E> for ThermiteFft<$E> {
            #[inline(always)]
            fn len(&self) -> usize {
                self.forward.len()
            }

            fn forward(&mut self, input: &[$E], re: &mut [$E], im: &mut [$E]) {
                self.forward.execute_r2c(input, &mut self.spectrum, &mut self.scratch);
                let bins = self.spectrum.len();
                let (re, im) = (&mut re[..bins], &mut im[..bins]);
                for k in 0..bins {
                    re[k] = self.spectrum[k].re;
                    im[k] = self.spectrum[k].im;
                }
            }

            fn inverse(&mut self, re: &[$E], im: &[$E], output: &mut [$E]) {
                let bins = self.spectrum.len();
                let (re, im) = (&re[..bins], &im[..bins]);
                for k in 0..bins {
                    self.spectrum[k] = Complex::new(re[k], im[k]);
                }
                self.spectrum[0].im = 0.0;
                self.spectrum[bins - 1].im = 0.0;
                let n = self.forward.len();
                self.inverse.execute_c2r(&self.spectrum, &mut output[..n], &mut self.scratch);
            }
        }
    };
}

impl_thermite_fft!(f32);
impl_thermite_fft!(f64);
