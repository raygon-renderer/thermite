//! The modified discrete cosine transform (J. P. Princen, A. W. Johnson and A. B. Bradley,
//! "Subband/transform coding using filter bank designs based on time domain aliasing
//! cancellation", Proc. IEEE ICASSP 1987):
//!
//! ```math
//! X_k = \sum_{n=0}^{2N-1} x_n \cos\Bigl[\frac{\pi}{N}\Bigl(n + \frac12 + \frac N2\Bigr)
//! \Bigl(k + \frac12\Bigr)\Bigr], \quad k < N,
//! ```
//!
//! computed by folding the `2N` samples to `N` (the time-domain aliasing) and one DCT-IV
//! (an `N/2`-point complex FFT). The inverse, [`imdct`], unfolds a DCT-IV. With a window
//! `w` of `2N` points that is symmetric and satisfies the Princen-Bradley condition
//! `$w_n^2 + w_{n+N}^2 = 1$`, applying `w` before [`mdct`] and after [`imdct`] and
//! overlap-adding blocks hopped by `N` reconstructs the signal exactly (the aliasing of
//! neighbouring blocks cancels).

use alloc::vec;
use alloc::vec::Vec;

use thermite::math::ScalarMath;
use thermite::prelude::*;

use super::dct::dct4;
use crate::conv::FftBackend;
use crate::fir::bessel_i0;

/// The MDCT of the `2N` samples `x` into the `N` coefficients `out`, with an FFT of
/// length `N / 2`.
///
/// # Panics
///
/// If `x` is not twice `out`, `N` is not a positive multiple of 2, or the FFT is not
/// `N / 2` long.
pub fn mdct<E: FloatElement + ScalarMath>(x: &[E], out: &mut [E], fft: &mut impl FftBackend<E>) {
    let n = out.len();
    assert!(x.len() == 2 * n && n >= 2 && n.is_multiple_of(2), "mdct takes 2N samples to N, N even");
    assert_eq!(fft.len(), n / 2, "the FFT must be N / 2 long");
    let (h, h3) = (n / 2, 3 * n / 2);
    let mut u = vec![E::ZERO; n];
    for m in 0..h {
        u[m] = -(x[h3 - 1 - m] + x[h3 + m]);
    }
    for m in h..n {
        u[m] = x[m - h] - x[h3 - 1 - m];
    }
    dct4(&u, out, fft);
}

/// The inverse MDCT of the `N` coefficients `x` into `2N` samples `out`:
/// `$y_n = \frac{2}{N} \sum_k X_k \cos[\frac{\pi}{N}(n + \frac12 + \frac N2)(k + \frac12)]$`, the
/// block with its time-domain aliasing, which windowed overlap-add cancels.
///
/// # Panics
///
/// As [`mdct`].
pub fn imdct<E: FloatElement + ScalarMath>(x: &[E], out: &mut [E], fft: &mut impl FftBackend<E>) {
    let n = x.len();
    assert!(out.len() == 2 * n && n >= 2 && n.is_multiple_of(2), "imdct takes N coefficients to 2N samples, N even");
    assert_eq!(fft.len(), n / 2, "the FFT must be N / 2 long");
    let mut v = vec![E::ZERO; n];
    dct4(x, &mut v, fft);
    let scale = (E::ONE + E::ONE) / E::from_int(n as thermite::LargeInt);
    let (h, h3) = (n / 2, 3 * n / 2);
    for i in 0..h {
        out[i] = v[i + h] * scale;
    }
    for i in h..h3 {
        out[i] = -(v[h3 - 1 - i] * scale);
    }
    for i in h3..2 * n {
        out[i] = -(v[i - h3] * scale);
    }
}

/// The sine window of `len` points, `$\sin(\pi (n + \frac12) / \text{len})$` (MP3, AAC
/// long blocks): Princen-Bradley for even `len`.
pub fn sine_window<E: FloatElement + ScalarMath>(len: usize) -> Vec<E> {
    let d = E::from_int(len as thermite::LargeInt);
    (0..len)
        .map(|i| ((E::from_int(i as thermite::LargeInt) + E::FRAC_1_2) / d).scalar_sin_pi())
        .collect()
}

/// The Vorbis power-complementary window of `len` points, `$\sin(\frac{\pi}{2}
/// \sin^2(\pi (n + \frac12) / \text{len}))$`: Princen-Bradley for even `len`.
pub fn vorbis_window<E: FloatElement + ScalarMath>(len: usize) -> Vec<E> {
    sine_window::<E>(len)
        .into_iter()
        .map(|s| (s * s * E::FRAC_1_2).scalar_sin_pi())
        .collect()
}

/// The Kaiser-Bessel-derived window of `len` points (even) with Kaiser parameter `beta`
/// (AAC, AC-3), as `scipy.signal.windows.kaiser_bessel_derived`: the square root of the
/// running sum of a Kaiser window of `len / 2 + 1` points, normalized by its total, then
/// mirrored. Princen-Bradley by construction.
///
/// # Panics
///
/// If `len` is odd or zero.
#[thermite::dispatch(V, outline)]
pub fn kbd_window<V: FloatVector>(len: usize, beta: V::Element) -> Vec<V::Element> {
    assert!(len >= 2 && len.is_multiple_of(2), "a KBD window has an even length");
    let half = len / 2;
    // Kaiser of half + 1 points: I0(beta sqrt(1 - (2i / half - 1)^2)) / I0(beta).
    let b = V::splat(beta);
    let kaiser: Vec<V::Element> = (0..=half)
        .map(|i| {
            let t = V::splat(V::Element::from_int(i as thermite::LargeInt) / V::Element::from_int(half as thermite::LargeInt));
            let r = (t * (V::ONE - t)).max(V::ZERO).sqrt();
            bessel_i0(b * (r + r)).extractv(0)
        })
        .collect();
    let total = kaiser.iter().fold(V::Element::ZERO, |s, &v| s + v);
    let mut w = vec![V::Element::ZERO; len];
    let mut run = V::Element::ZERO;
    for i in 0..half {
        run = run + kaiser[i];
        let v = V::splat(run / total).sqrt().extractv(0);
        w[i] = v;
        w[len - 1 - i] = v;
    }
    w
}
