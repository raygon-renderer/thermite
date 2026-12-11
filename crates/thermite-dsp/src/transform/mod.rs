//! Real transforms: discrete cosine and sine transforms of types I-IV, the modified
//! discrete cosine transform with its windows (both on a real FFT), and lifting wavelet
//! transforms ([`Dwt`]: decimated, stationary and MODWT, whole-signal or streamed block by
//! block).

use alloc::vec;

use thermite::prelude::*;

use crate::conv::FftBackend;

mod dct;
mod mdct;

pub use dct::{Kind, dct, dst, fft_len};
pub use mdct::{imdct, kbd_window, mdct, sine_window, vorbis_window};

mod wavelet;
pub use wavelet::*;

mod wavelet_stream;
pub use wavelet_stream::{DwtAnalyzer, DwtSynthesizer, Subbands, stream_latency};

mod swt_stream;
pub use swt_stream::{SwtAnalyzer, SwtSynthesizer};

/// The complex DFT `$Z_k = \sum_n z_n e^{-2\pi i k n / M}$` of `(re, im)` with a real FFT of
/// length `M`: the transforms of the real and imaginary parts, each completed by Hermitian
/// symmetry, combined as `$X + iY$`.
pub(crate) fn complex_fft<E: FloatElement>(fft: &mut impl FftBackend<E>, re: &[E], im: &[E], out_re: &mut [E], out_im: &mut [E]) {
    let m = fft.len();
    let half = m / 2 + 1;
    let (mut xr, mut xi) = (vec![E::ZERO; half], vec![E::ZERO; half]);
    let (mut yr, mut yi) = (vec![E::ZERO; half], vec![E::ZERO; half]);
    fft.forward(re, &mut xr, &mut xi);
    fft.forward(im, &mut yr, &mut yi);
    for k in 0..m {
        let (a, b, c, d) = if k < half {
            (xr[k], xi[k], yr[k], yi[k])
        } else {
            (xr[m - k], -xi[m - k], yr[m - k], -yi[m - k])
        };
        // (a + ib) + i (c + id).
        out_re[k] = a - d;
        out_im[k] = b + c;
    }
}
