//! Fixed-ratio, fixed-length resampling at init (e.g. HRIRs to the running rate).

use alloc::vec;
use alloc::vec::Vec;

use thermite::math::ScalarMath;

/// `I0(x)`, the modified Bessel function of order 0 (power series, for Kaiser windows).
#[thermite::no_panic]
fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term, q) = (1.0, 1.0, x * x / 4.0);
    let mut k = 1.0;
    while term > 1e-17 * sum {
        term *= q / (k * k);
        sum += term;
        k += 1.0;
    }
    sum
}

/// A Kaiser-windowed sinc resampler for signals of one length, from rate `from` to rate
/// `to`: `half` input samples each side, window `beta`, cut off at `0.97` of the lower
/// Nyquist rate. Output length `ceil(len to / from)`. Samples outside the input are
/// zero.
///
/// The weights depend only on the output index, so they are computed once and every
/// signal of that length reuses them (a whole HRIR set costs one table). The window
/// gives a stopband about `beta / 0.1102 + 8.7` dB down (Kaiser's formula). [`resample`]
/// uses `half = 32`, `beta = 10` (about 100 dB).
#[derive(Debug, Clone)]
pub struct Resampler {
    len_in: usize,
    /// First input index per output sample.
    first: Vec<usize>,
    /// `2 half` weights per output sample, zero past the input's ends.
    weights: Vec<f64>,
    half: usize,
}

#[thermite::no_panic_all]
impl Resampler {
    /// Weights for signals of `len_in` samples from rate `from` to rate `to`, with
    /// `half` taps each side and Kaiser `beta`.
    #[may_panic]
    pub fn new(len_in: usize, from: f64, to: f64, half: usize, beta: f64) -> Self {
        let ratio = to / from;
        // Not through the rounded ratio, which would put a whole length just above itself.
        let len = (len_in as f64 * to / from).ceil() as usize;
        let fc = 0.97 * if ratio < 1.0 { ratio } else { 1.0 };
        let norm = bessel_i0(beta);
        let width = 2 * half;
        let mut first = vec![0; len];
        let mut weights = vec![0.0; len * width];
        for m in 0..len {
            let t = m as f64 / ratio;
            let start = t.floor() as isize - half as isize + 1;
            first[m] = start.max(0) as usize;
            for j in 0..width {
                let n = start + j as isize;
                if n < 0 || n as usize >= len_in {
                    continue;
                }
                let u = t - n as f64;
                let r = u / half as f64;
                if r.abs() >= 1.0 {
                    continue;
                }
                let arg = core::f64::consts::PI * fc * u;
                let sinc = if arg == 0.0 { 1.0 } else { arg.scalar_sin() / arg };
                // Stored from `first[m]`, so clipped leading taps shift down.
                let k = (n as usize) - first[m];
                weights[m * width + k] = fc * sinc * bessel_i0(beta * (1.0 - r * r).scalar_sqrt()) / norm;
            }
        }
        Self {
            len_in,
            first,
            weights,
            half,
        }
    }

    /// Output length.
    #[inline(always)]
    pub fn len_out(&self) -> usize {
        self.first.len()
    }

    /// Resamples `x` into `out` (`len_out()` samples).
    ///
    /// # Panics
    ///
    /// If `x` is not the length this resampler was made for, or `out` is not
    /// `len_out()`.
    #[may_panic]
    pub fn process(&self, x: &[f64], out: &mut [f64]) {
        assert!(
            x.len() == self.len_in && out.len() == self.len_out(),
            "resampler lengths"
        );
        let width = 2 * self.half;
        for (m, o) in out.iter_mut().enumerate() {
            let w = &self.weights[m * width..][..width];
            let n = (self.len_in - self.first[m]).min(width);
            *o = w[..n].iter().zip(&x[self.first[m]..][..n]).map(|(a, b)| a * b).sum();
        }
    }
}

/// Resamples `x` from rate `from` to rate `to` with a Kaiser-windowed sinc (see
/// [`Resampler`]).
pub fn resample_with(x: &[f64], from: f64, to: f64, half: usize, beta: f64) -> Vec<f64> {
    let r = Resampler::new(x.len(), from, to, half, beta);
    let mut out = vec![0.0; r.len_out()];
    r.process(x, &mut out);
    out
}

/// [`resample_with`] at `half = 32`, `beta = 10`.
pub fn resample(x: &[f64], from: f64, to: f64) -> Vec<f64> {
    resample_with(x, from, to, 32, 10.0)
}
