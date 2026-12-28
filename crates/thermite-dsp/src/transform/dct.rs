//! Discrete cosine and sine transforms of types I to IV through a real FFT, unnormalized
//! as `scipy.fft.dct` / `dst` (`norm="backward"`):
//!
//! | type | `$y_k$` | inverse | FFT length |
//! |---|---|---|---|
//! | DCT-I | `$x_0 + (-1)^k x_{N-1} + 2 \sum_{n=1}^{N-2} x_n \cos \frac{\pi k n}{N-1}$` | DCT-I / `2(N-1)` | `2(N-1)` |
//! | DCT-II | `$2 \sum_n x_n \cos \frac{\pi k (2n+1)}{2N}$` | DCT-III / `2N` | `N` |
//! | DCT-III | `$x_0 + 2 \sum_{n \ge 1} x_n \cos \frac{\pi n (2k+1)}{2N}$` | DCT-II / `2N` | `N` |
//! | DCT-IV | `$2 \sum_n x_n \cos \frac{\pi (2n+1)(2k+1)}{4N}$` | DCT-IV / `2N` | `N/2` |
//! | DST-I | `$2 \sum_n x_n \sin \frac{\pi (k+1)(n+1)}{N+1}$` | DST-I / `2(N+1)` | `2(N+1)` |
//! | DST-II | `$2 \sum_n x_n \sin \frac{\pi (k+1)(2n+1)}{2N}$` | DST-III / `2N` | `N` |
//! | DST-III | `$(-1)^k x_{N-1} + 2 \sum_{n=0}^{N-2} x_n \sin \frac{\pi (n+1)(2k+1)}{2N}$` | DST-II / `2N` | `N` |
//! | DST-IV | `$2 \sum_n x_n \sin \frac{\pi (2n+1)(2k+1)}{4N}$` | DST-IV / `2N` | `N/2` |
//!
//! Types II and III use Makhoul's reordering into one real FFT of the same length (J.
//! Makhoul, "A fast cosine transform in one and two dimensions", IEEE Trans. ASSP 28(1),
//! 1980). Type IV pairs even and reversed odd samples into an `N/2`-point complex FFT
//! (two real FFTs) between two twiddle rotations. Type I is the real FFT of the even (DST:
//! odd) extension. The sine transforms reduce to the cosine ones by reversal and sign
//! alternation. Every twiddle angle is an exact rational multiple of pi.

use alloc::vec;
use alloc::vec::Vec;

use thermite::math::ScalarMath;
use thermite::prelude::*;

use super::complex_fft;
use crate::conv::FftBackend;

/// The four transform types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// Type I.
    I,
    /// Type II (the "DCT").
    II,
    /// Type III (the inverse DCT, unnormalized).
    III,
    /// Type IV.
    IV,
}

/// The FFT length a transform of `n` points of `kind` needs (sine transforms with `sine`).
/// Backends that only take even lengths, such as [`RealFft`](crate::conv::RealFft), then
/// need even `n` for types II and III and `n` a multiple of 4 for type IV.
#[thermite::no_panic]
pub fn fft_len(kind: Kind, n: usize, sine: bool) -> usize {
    match (kind, sine) {
        (Kind::I, false) => 2 * (n - 1),
        (Kind::I, true) => 2 * (n + 1),
        (Kind::II | Kind::III, _) => n,
        (Kind::IV, _) => n / 2,
    }
}

/// The DCT of `kind` of `x` into `out` (same length), with an FFT of
/// [`fft_len`]`(kind, n, false)`.
///
/// # Panics
///
/// If the lengths do not match, the FFT has the wrong length, `n < 2` for type I, or `n`
/// is odd for type IV.
pub fn dct<E: FloatElement + ScalarMath>(kind: Kind, x: &[E], out: &mut [E], fft: &mut impl FftBackend<E>) {
    let n = x.len();
    assert!(out.len() == n && n > 0, "x and out must have the same nonzero length");
    assert!(kind != Kind::I || n >= 2, "DCT-I needs at least two points");
    assert!(kind != Kind::IV || n.is_multiple_of(2), "DCT-IV needs an even length");
    assert_eq!(fft.len(), fft_len(kind, n, false), "wrong FFT length");
    match kind {
        Kind::I => dct1(x, out, fft),
        Kind::II => dct2(x, out, fft),
        Kind::III => dct3(x, out, fft),
        Kind::IV => {
            dct4(x, out, fft);
            for v in out.iter_mut() {
                *v = *v + *v;
            }
        }
    }
}

/// The DST of `kind` of `x` into `out`, with an FFT of [`fft_len`]`(kind, n, true)`.
///
/// # Panics
///
/// As [`dct`] (type I needs `n >= 1`).
pub fn dst<E: FloatElement + ScalarMath>(kind: Kind, x: &[E], out: &mut [E], fft: &mut impl FftBackend<E>) {
    let n = x.len();
    assert!(out.len() == n && n > 0, "x and out must have the same nonzero length");
    assert!(kind != Kind::IV || n.is_multiple_of(2), "DST-IV needs an even length");
    assert_eq!(fft.len(), fft_len(kind, n, true), "wrong FFT length");
    match kind {
        Kind::I => {
            // Odd extension [0, x, 0, -x reversed]: FFT_k = -2i sum x_m sin(pi k (m + 1) / (N + 1)).
            let m = 2 * (n + 1);
            let mut e = vec![E::ZERO; m];
            for i in 0..n {
                e[i + 1] = x[i];
                e[m - 1 - i] = -x[i];
            }
            let (mut re, mut im) = (vec![E::ZERO; m / 2 + 1], vec![E::ZERO; m / 2 + 1]);
            fft.forward(&e, &mut re, &mut im);
            for k in 0..n {
                out[k] = -im[k + 1];
            }
        }
        Kind::II => {
            // DST-II(x)_k = DCT-II((-1)^n x)_{N-1-k}.
            let alt: Vec<E> = x.iter().enumerate().map(|(i, &v)| if i % 2 == 1 { -v } else { v }).collect();
            let mut tmp = vec![E::ZERO; n];
            dct2(&alt, &mut tmp, fft);
            for k in 0..n {
                out[k] = tmp[n - 1 - k];
            }
        }
        Kind::III => {
            // DST-III(x)_k = (-1)^k DCT-III(x reversed)_k.
            let rev: Vec<E> = x.iter().rev().copied().collect();
            dct3(&rev, out, fft);
            for (k, v) in out.iter_mut().enumerate() {
                if k % 2 == 1 {
                    *v = -*v;
                }
            }
        }
        Kind::IV => {
            // DST-IV(x)_k = (-1)^k DCT-IV(x reversed)_k.
            let rev: Vec<E> = x.iter().rev().copied().collect();
            dct4(&rev, out, fft);
            for (k, v) in out.iter_mut().enumerate() {
                let w = *v + *v;
                *v = if k % 2 == 1 { -w } else { w };
            }
        }
    }
}

/// `cos` and `sin` of `pi num / den`.
#[inline(always)]
#[thermite::no_panic]
fn cis<E: FloatElement + ScalarMath>(num: usize, den: usize) -> (E, E) {
    let t = E::from_int(num as thermite::LargeInt) / E::from_int(den as thermite::LargeInt);
    (t.scalar_cos_pi(), t.scalar_sin_pi())
}

fn dct1<E: FloatElement + ScalarMath>(x: &[E], out: &mut [E], fft: &mut impl FftBackend<E>) {
    let n = x.len();
    let m = 2 * (n - 1);
    let mut e = vec![E::ZERO; m];
    e[..n].copy_from_slice(x);
    for i in 1..n - 1 {
        e[m - i] = x[i];
    }
    let (mut re, mut im) = (vec![E::ZERO; m / 2 + 1], vec![E::ZERO; m / 2 + 1]);
    fft.forward(&e, &mut re, &mut im);
    out.copy_from_slice(&re[..n]);
}

fn dct2<E: FloatElement + ScalarMath>(x: &[E], out: &mut [E], fft: &mut impl FftBackend<E>) {
    let n = x.len();
    // v = even samples, then odd samples reversed.
    let mut v = vec![E::ZERO; n];
    for i in 0..n.div_ceil(2) {
        v[i] = x[2 * i];
    }
    for i in 0..n / 2 {
        v[n - 1 - i] = x[2 * i + 1];
    }
    let half = n / 2 + 1;
    let (mut re, mut im) = (vec![E::ZERO; half], vec![E::ZERO; half]);
    fft.forward(&v, &mut re, &mut im);
    for k in 0..n {
        // V_k, from the conjugate half above n / 2.
        let (vr, vi) = if k < half { (re[k], im[k]) } else { (re[n - k], -im[n - k]) };
        // 2 Re(e^{-i pi k / 2N} V_k).
        let (c, s) = cis::<E>(k, 2 * n);
        let y = c.mul_add(vr, s * vi);
        out[k] = y + y;
    }
}

fn dct3<E: FloatElement + ScalarMath>(y: &[E], out: &mut [E], fft: &mut impl FftBackend<E>) {
    let n = y.len();
    // The inverse of dct2 times 2N: V_k = e^{i pi k / 2N} (y_k - i y_{N-k}) / 2 (y_N = 0),
    // v = IDFT(V) (real), x_{2i} = v_i, x_{2i+1} = v_{N-1-i}. The unnormalized inverse
    // FFT supplies N, so V carries the remaining factor 2 / 2 = 1.
    let half = n / 2 + 1;
    let (mut re, mut im) = (vec![E::ZERO; half], vec![E::ZERO; half]);
    for k in 0..half {
        let (a, b) = (y[k], if k == 0 { E::ZERO } else { y[n - k] });
        let (c, s) = cis::<E>(k, 2 * n);
        // (c + i s)(a - i b) = (c a + s b) + i (s a - c b).
        re[k] = c.mul_add(a, s * b);
        im[k] = s.mul_add(a, -(c * b));
    }
    let mut v = vec![E::ZERO; n];
    fft.inverse(&re, &im, &mut v);
    for i in 0..n.div_ceil(2) {
        out[2 * i] = v[i];
    }
    for i in 0..n / 2 {
        out[2 * i + 1] = v[n - 1 - i];
    }
}

/// `$\sum_n x_n \cos \frac{\pi (2n+1)(2k+1)}{4N}$` (half of scipy's DCT-IV): with `$t_n =
/// (x_{2n} + i x_{N-1-2n}) e^{-i\pi(4n+1)/4N}$`, `$T = \mathrm{DFT}_{N/2}(t)$` and `$C_k = T_k
/// e^{-i\pi k/N}$`, `$y_{2k} = \operatorname{Re} C_k$` and `$y_{N-1-2k} = -\operatorname{Im}
/// C_k$`.
pub(crate) fn dct4<E: FloatElement + ScalarMath>(x: &[E], out: &mut [E], fft: &mut impl FftBackend<E>) {
    let n = x.len();
    let m = n / 2;
    let (mut tr, mut ti) = (vec![E::ZERO; m], vec![E::ZERO; m]);
    for i in 0..m {
        let (a, b) = (x[2 * i], x[n - 1 - 2 * i]);
        let (c, s) = cis::<E>(4 * i + 1, 4 * n);
        // (a + i b)(c - i s).
        tr[i] = a.mul_add(c, b * s);
        ti[i] = b.mul_add(c, -(a * s));
    }
    let (mut cr, mut ci) = (vec![E::ZERO; m], vec![E::ZERO; m]);
    complex_fft(fft, &tr, &ti, &mut cr, &mut ci);
    for k in 0..m {
        let (c, s) = cis::<E>(k, n);
        let (re, im) = (cr[k].mul_add(c, ci[k] * s), ci[k].mul_add(c, -(cr[k] * s)));
        out[2 * k] = re;
        out[n - 1 - 2 * k] = -im;
    }
}
