//! Frequency responses: linear time-invariant filters applied to spectra by multiplying
//! each bin by `$H(e^{j\omega})$`.
//!
//! Multiplying the bins of an `n`-point DFT is circular convolution: it equals the
//! time-domain filter only when the frame is zero-padded past the end of the filter's
//! impulse response. Short responses (shelves, gentle EQ, first-order sections) fit in a
//! modest pad. A high-Q resonance rings for a long time and wraps around the frame
//! (time aliasing) unless the pad covers its decay.

use thermite::const_splat;
use thermite::math::TranscendentalMath;
use thermite::math::policy::Policy;
use thermite::prelude::*;
use thermite_complex::{Complex, RealValue};

use super::{BiquadCoefs, FirstOrderCoefs, SvfCoefs};
use crate::policy::DefaultDspPolicy;

/// A frequency `w` in radians per sample (`$\omega = 2\pi f / f_s$`) with the powers of
/// `$z^{-1} = e^{-j\omega}$` that rational responses need, computed once and shared by
/// every response evaluated there.
#[derive(Debug, Clone, Copy)]
pub struct Bin<V> {
    /// The frequency in radians per sample.
    pub w: V,
    /// `$z^{-1} = \cos\omega - j \sin\omega$`.
    pub z1: Complex<V>,
    /// `$z^{-2} = \cos 2\omega - j \sin 2\omega$`.
    pub z2: Complex<V>,
}

#[thermite::no_panic_all]
impl<V: TranscendentalMath + RealValue> Bin<V> {
    /// The bin at `w` radians per sample.
    #[inline(always)]
    pub fn new(w: V) -> Self {
        Self::new_p::<DefaultDspPolicy>(w)
    }

    /// [`Bin::new`] with `sin_cos` evaluated under policy `P`.
    #[inline(always)]
    pub fn new_p<P: Policy>(w: V) -> Self {
        let (sin, cos) = w.sin_cos_p::<P>();
        let s = -sin;
        Self {
            w,
            z1: Complex { re: cos, im: s },
            // Double angle: cos 2w = (c + s)(c - s), -sin 2w = 2 c s.
            z2: Complex {
                re: (cos + s) * (cos - s),
                im: (cos + cos) * s,
            },
        }
    }
}

/// A linear time-invariant filter with a closed-form frequency response, so it can run
/// on spectra as well as on samples.
///
/// Only [`response_at`](Self::response_at) is required. The `apply_*` methods multiply
/// whole spectra by it, evaluating one [`Bin`] per bin. Arrays and pairs of responses
/// are cascades: their response is the product, sharing each [`Bin`].
///
/// Spectra are the `n / 2 + 1` bins of an `n`-point real DFT, DC first, in one of two
/// layouts:
///
/// - [`apply_bins`](Self::apply_bins): `&mut [Complex<V>]` with **lanes as channels**,
///   element `k` holding bin `k` of every lane's spectrum. Each lane applies its own
///   filter, as in the time domain.
/// - [`apply_split`](Self::apply_split): split real and imaginary slices of one
///   spectrum, loaded `LANES` **consecutive bins** at a time. Every lane must hold the
///   same filter (checked in debug builds).
///
/// Multiplying the bins of an `n`-point DFT is circular convolution: it equals the
/// time-domain filter only when the frame is zero-padded past the end of the filter's
/// impulse response. Short responses (shelves, gentle EQ, first-order sections) fit in a
/// modest pad. A high-Q resonance rings for a long time and wraps around the frame
/// (time aliasing) unless the pad covers its decay.
#[thermite::no_panic_all]
pub trait FrequencyResponse<V: TranscendentalMath + RealValue> {
    /// `$H(e^{j\omega})$` at `bin`.
    fn response_at(&self, bin: &Bin<V>) -> Complex<V>;

    /// `$H(e^{j\omega})$` at `w` radians per sample.
    #[inline(always)]
    fn response(&self, w: V) -> Complex<V> {
        self.response_at(&Bin::new(w))
    }

    /// Multiplies `bins` (lanes as channels, bin `k` at `$\omega = 2\pi k / n$`,
    /// `n = fft_len`) by the response.
    #[inline(always)]
    fn apply_bins(&self, bins: &mut [Complex<V>], fft_len: usize) {
        apply_bins_p::<V, Self, DefaultDspPolicy>(self, bins, fft_len);
    }

    /// [`apply_bins`](Self::apply_bins) with math functions evaluated under policy `P`.
    #[inline(always)]
    fn apply_bins_p<P: Policy>(&self, bins: &mut [Complex<V>], fft_len: usize) {
        apply_bins_p::<V, Self, P>(self, bins, fft_len);
    }

    /// Multiplies one spectrum held as split `re` / `im` slices (lanes as consecutive
    /// bins, bin `k` at `$\omega = 2\pi k / n$`, `n = fft_len`) by the response. Every
    /// lane must hold the same filter.
    ///
    /// # Panics
    ///
    /// If `re` and `im` differ in length.
    #[inline(always)]
    #[may_panic]
    fn apply_split(&self, re: &mut [V::Element], im: &mut [V::Element], fft_len: usize) {
        apply_split_p::<V, Self, DefaultDspPolicy>(self, re, im, fft_len);
    }

    /// [`apply_split`](Self::apply_split) with math functions evaluated under policy `P`.
    #[inline(always)]
    #[may_panic]
    fn apply_split_p<P: Policy>(&self, re: &mut [V::Element], im: &mut [V::Element], fft_len: usize) {
        apply_split_p::<V, Self, P>(self, re, im, fft_len);
    }
}

/// Bin spacing `$2\pi / n$` in radians per sample.
#[inline(always)]
#[thermite::no_panic]
fn bin_spacing<V: FloatVector>(fft_len: usize) -> V {
    V::TAU / V::splat(<V::Element as FloatElement>::from_int(fft_len as thermite::LargeInt))
}

#[thermite::dispatch(V, outline)]
#[thermite::no_panic]
fn apply_bins_p<V: TranscendentalMath + RealValue, F: FrequencyResponse<V> + ?Sized, P: Policy>(
    f: &F,
    bins: &mut [Complex<V>],
    fft_len: usize,
) {
    let step = bin_spacing::<V>(fft_len);
    // Exact integers, so each w is one rounding of k * step.
    let mut k = V::ZERO;
    for b in bins.iter_mut() {
        *b *= f.response_at(&Bin::new_p::<P>(k * step));
        k += V::ONE;
    }
}

#[thermite::dispatch(V, outline)]
fn apply_split_p<V: TranscendentalMath + RealValue, F: FrequencyResponse<V> + ?Sized, P: Policy>(
    f: &F,
    re: &mut [V::Element],
    im: &mut [V::Element],
    fft_len: usize,
) {
    assert_eq!(re.len(), im.len(), "re and im differ in length");
    debug_assert!(
        {
            let h = f.response_at(&Bin::new_p::<P>(V::ONE));
            h.re.cmp_eq(V::splat(h.re.extractv(0))).all() && h.im.cmp_eq(V::splat(h.im.extractv(0))).all()
        },
        "apply_split needs the same filter in every lane"
    );

    let step = bin_spacing::<V>(fft_len);
    let lanes = V::splat(<V::Element as FloatElement>::from_int(V::LANES as thermite::LargeInt));
    let n = re.len();
    let im = &mut im[..n];
    let mut k = V::indexed();
    let mut i = 0;
    while i + V::LANES <= n {
        let b = Complex {
            re: V::from_slice(&re[i..i + V::LANES]),
            im: V::from_slice(&im[i..i + V::LANES]),
        };
        let y = b * f.response_at(&Bin::new_p::<P>(k * step));
        y.re.copy_to_slice(&mut re[i..i + V::LANES]);
        y.im.copy_to_slice(&mut im[i..i + V::LANES]);
        k += lanes;
        i += V::LANES;
    }
    if i < n {
        let zero = <V::Element as FloatElement>::from_int(0);
        let b = Complex {
            re: V::from_slice_or(&re[i..], zero),
            im: V::from_slice_or(&im[i..], zero),
        };
        let y = b * f.response_at(&Bin::new_p::<P>(k * step));
        y.re.copy_to_slice_partial(&mut re[i..]);
        y.im.copy_to_slice_partial(&mut im[i..]);
    }
}

/// `$H = \frac{b_0 + b_1 z^{-1} + b_2 z^{-2}}{1 + a_1 z^{-1} + a_2 z^{-2}}$`.
#[thermite::no_panic_all]
impl<V: TranscendentalMath + RealValue, S: IntoVector<V>> FrequencyResponse<V> for BiquadCoefs<S> {
    #[inline(always)]
    fn response_at(&self, bin: &Bin<V>) -> Complex<V> {
        let c: BiquadCoefs<V> = self.into_vector();
        let (z1, z2) = (bin.z1, bin.z2);
        let num = Complex {
            re: c.b2.mul_adde(z2.re, c.b1.mul_adde(z1.re, c.b0)),
            im: c.b2.mul_adde(z2.im, c.b1 * z1.im),
        };
        let den = Complex {
            re: c.a2.mul_adde(z2.re, c.a1.mul_adde(z1.re, V::ONE)),
            im: c.a2.mul_adde(z2.im, c.a1 * z1.im),
        };
        num / den
    }
}

/// `$H = \frac{b_0 + b_1 z^{-1}}{1 - p z^{-1}}$`.
#[thermite::no_panic_all]
impl<V: TranscendentalMath + RealValue, S: IntoVector<V>> FrequencyResponse<V> for FirstOrderCoefs<S> {
    #[inline(always)]
    fn response_at(&self, bin: &Bin<V>) -> Complex<V> {
        let c: FirstOrderCoefs<V> = self.into_vector();
        let z1 = bin.z1;
        let num = Complex {
            re: c.b1.mul_adde(z1.re, c.b0),
            im: c.b1 * z1.im,
        };
        let den = Complex {
            re: c.p.nmul_adde(z1.re, V::ONE),
            im: -(c.p * z1.im),
        };
        num / den
    }
}

/// The bilinear map is exact at `$s = j \tan(\omega / 2) / g$` in the SVF's normalized
/// frequency: `$H = m_0 + (m_1 s + m_2) / (s^2 + k s + 1)$`. Numerator and denominator are
/// scaled by `$(g \cos(\omega / 2))^2$`, so the response stays well-conditioned near DC
/// (no cancellation against `$z = 1$`) and finite at Nyquist (`$H = m_0$`).
#[thermite::no_panic_all]
impl<V: TranscendentalMath + RealValue, S: IntoVector<V>> FrequencyResponse<V> for SvfCoefs<S> {
    #[inline(always)]
    fn response_at(&self, bin: &Bin<V>) -> Complex<V> {
        let k: SvfCoefs<V> = self.into_vector();
        let half: V = const_splat!(ratio <V::Element>: 1 / 2);
        let (s, c) = (bin.w * half).sin_cos();
        let gc = k.g * c;
        let num = Complex {
            re: k.m2 * gc * gc,
            im: k.m1 * s * gc,
        };
        let den = Complex {
            re: gc.mul_adde(gc, -(s * s)),
            im: k.k * s * gc,
        };
        num / den + Complex::real(k.m0)
    }
}

/// A filter whose group delay has a closed form: `$\tau(\omega) = -\frac{d}{d\omega}
/// \arg H(e^{j\omega})$`, in samples.
///
/// At a zero of `H` on the unit circle (a notch frequency) the phase jumps and the delay
/// is not finite there.
#[thermite::no_panic_all]
pub trait GroupDelay<V: TranscendentalMath + RealValue>: FrequencyResponse<V> {
    /// `$\tau(\omega)$` at `bin`, in samples.
    fn group_delay_at(&self, bin: &Bin<V>) -> V;

    /// `$\tau(\omega)$` at `w` radians per sample.
    #[inline(always)]
    fn group_delay(&self, w: V) -> V {
        self.group_delay_at(&Bin::new(w))
    }
}

/// `$\mathrm{Re}(x / y)$`.
#[inline(always)]
#[thermite::no_panic]
fn re_ratio<V: FloatVector + RealValue>(x: Complex<V>, y: Complex<V>) -> V {
    x.re.mul_adde(y.re, x.im * y.im) / y.norm_sqr()
}

/// For `$P(z^{-1}) = \sum_n p_n z^{-n}$` the phase slope is `$-\mathrm{Re}(\sum_n n p_n
/// z^{-n} / P)$`, so `$\tau = \mathrm{Re}(B_w / B) - \mathrm{Re}(A_w / A)$` with the
/// index-weighted sums `$B_w = b_1 z^{-1} + 2 b_2 z^{-2}$` and `$A_w = a_1 z^{-1} + 2 a_2
/// z^{-2}$`.
#[thermite::no_panic_all]
impl<V: TranscendentalMath + RealValue, S: IntoVector<V>> GroupDelay<V> for BiquadCoefs<S> {
    #[inline(always)]
    fn group_delay_at(&self, bin: &Bin<V>) -> V {
        let c: BiquadCoefs<V> = self.into_vector();
        let (z1, z2) = (bin.z1, bin.z2);
        let (b2w, a2w) = (c.b2 + c.b2, c.a2 + c.a2);
        let num = Complex {
            re: c.b2.mul_adde(z2.re, c.b1.mul_adde(z1.re, c.b0)),
            im: c.b2.mul_adde(z2.im, c.b1 * z1.im),
        };
        let num_w = Complex {
            re: b2w.mul_adde(z2.re, c.b1 * z1.re),
            im: b2w.mul_adde(z2.im, c.b1 * z1.im),
        };
        let den = Complex {
            re: c.a2.mul_adde(z2.re, c.a1.mul_adde(z1.re, V::ONE)),
            im: c.a2.mul_adde(z2.im, c.a1 * z1.im),
        };
        let den_w = Complex {
            re: a2w.mul_adde(z2.re, c.a1 * z1.re),
            im: a2w.mul_adde(z2.im, c.a1 * z1.im),
        };
        re_ratio(num_w, num) - re_ratio(den_w, den)
    }
}

/// `$\tau = \mathrm{Re}(b_1 z^{-1} / B) + \mathrm{Re}(p z^{-1} / (1 - p z^{-1}))$`.
#[thermite::no_panic_all]
impl<V: TranscendentalMath + RealValue, S: IntoVector<V>> GroupDelay<V> for FirstOrderCoefs<S> {
    #[inline(always)]
    fn group_delay_at(&self, bin: &Bin<V>) -> V {
        let c: FirstOrderCoefs<V> = self.into_vector();
        let z1 = bin.z1;
        let num = Complex {
            re: c.b1.mul_adde(z1.re, c.b0),
            im: c.b1 * z1.im,
        };
        let den = Complex {
            re: c.p.nmul_adde(z1.re, V::ONE),
            im: -(c.p * z1.im),
        };
        re_ratio(z1 * c.b1, num) + re_ratio(z1 * c.p, den)
    }
}

/// In the SVF's analog form `$H = N(s) / D(s)$`, `$D = s^2 + k s + 1$`, `$N = n_2 s^2 + n_1 s
/// + n_0$` with `$n_2 = m_0$`, `$n_1 = m_0 k + m_1$`, `$n_0 = m_0 + m_2$`. The analog delay
/// `$\mathrm{Re}(D'/D) - \mathrm{Re}(N'/N)$` at `$s = j x$`, `$x = \tan(\omega / 2) / g$`, times
/// `$dx / d\omega = 1 / (2 g \cos^2(\omega / 2))$`, is, with `$\gamma = g \cos(\omega / 2)$` and
/// `$\sigma = \sin(\omega / 2)$`,
///
/// ```math
/// \tau = \frac{g}{2} \left( \frac{k (\gamma^2 + \sigma^2)}{|\gamma^2 - \sigma^2 + j k \sigma
/// \gamma|^2} - \frac{n_1 (n_0 \gamma^2 + n_2 \sigma^2)}{|n_0 \gamma^2 - n_2 \sigma^2 + j n_1
/// \sigma \gamma|^2} \right),
/// ```
///
/// which has no cancellation near DC and is finite at Nyquist.
///
/// Numerator zeros at DC (`$n_0 = 0$`) or at infinity (Nyquist, `$n_2 = 0$`) make the
/// second fraction 0/0 there. With the common factor cancelled it is `$n_1 n_2 / (n_1^2
/// \gamma^2 + n_2^2 \sigma^2)$` or `$n_1 n_0 / (n_0^2 \gamma^2 + n_1^2 \sigma^2)$`, and an even
/// numerator (`$n_1 = 0$`: lowpass, highpass, notch) is real on the axis and adds no delay,
/// so these delays stay finite on the whole band. `$n_1$` is computed unfused, so the
/// designs whose `$m_1$` is `$-m_0 k$` give exactly 0.
#[thermite::no_panic_all]
impl<V: TranscendentalMath + RealValue, S: IntoVector<V>> GroupDelay<V> for SvfCoefs<S> {
    #[inline(always)]
    fn group_delay_at(&self, bin: &Bin<V>) -> V {
        let k: SvfCoefs<V> = self.into_vector();
        let half: V = const_splat!(ratio <V::Element>: 1 / 2);
        let (s, c) = (bin.w * half).sin_cos();
        let gc = k.g * c;
        let (g2, s2) = (gc * gc, s * s);
        let sg = s * gc;
        let (n2, n1, n0) = (k.m0, k.m0 * k.k + k.m1, k.m0 + k.m2);
        let den = Complex {
            re: g2 - s2,
            im: k.k * sg,
        };
        let num = Complex {
            re: n0.mul_adde(g2, -(n2 * s2)),
            im: n1 * sg,
        };
        let td = k.k * (g2 + s2) / den.norm_sqr();
        let general = n1 * n0.mul_adde(g2, n2 * s2) / num.norm_sqr();
        let dc_zero = n1 * n2 / (n1 * n1).mul_adde(g2, n2 * n2 * s2);
        let top_zero = n1 * n0 / (n0 * n0).mul_adde(g2, n1 * n1 * s2);
        let (z0, z2) = (n0.cmp_eq(V::ZERO), n2.cmp_eq(V::ZERO));
        let tn = z0.select(dc_zero, z2.select(top_zero, general));
        let tn = (n1.cmp_eq(V::ZERO) | (z0 & z2)).select(V::ZERO, tn);
        (td - tn) * k.g * half
    }
}

/// A cascade: the sum of the delays.
#[thermite::no_panic_all]
impl<V: TranscendentalMath + RealValue, F: GroupDelay<V>, const N: usize> GroupDelay<V> for [F; N] {
    #[inline(always)]
    fn group_delay_at(&self, bin: &Bin<V>) -> V {
        let mut t = V::ZERO;
        for i in 0..N {
            t += self[i].group_delay_at(bin);
        }
        t
    }
}

/// A cascade of two: the sum of the delays.
#[thermite::no_panic_all]
impl<V: TranscendentalMath + RealValue, A: GroupDelay<V>, B: GroupDelay<V>> GroupDelay<V> for (A, B) {
    #[inline(always)]
    fn group_delay_at(&self, bin: &Bin<V>) -> V {
        self.0.group_delay_at(bin) + self.1.group_delay_at(bin)
    }
}

/// `$H(e^{j\omega_k})$` on the grid `$\omega_k = \pi k / n$`, `k = 0..n` with `n =
/// out.len()` (DC up to, not including, Nyquist), each lane its own filter.
#[inline(always)]
#[thermite::no_panic]
pub fn freqz<V: TranscendentalMath + RealValue, F: FrequencyResponse<V> + ?Sized>(f: &F, out: &mut [Complex<V>]) {
    freqz_p::<V, F, DefaultDspPolicy>(f, out);
}

/// [`freqz`] with math functions evaluated under policy `P`.
#[thermite::dispatch(V, outline)]
#[thermite::no_panic]
pub fn freqz_p<V: TranscendentalMath + RealValue, F: FrequencyResponse<V> + ?Sized, P: Policy>(
    f: &F,
    out: &mut [Complex<V>],
) {
    let step = V::PI / V::splat(<V::Element as FloatElement>::from_int(out.len() as thermite::LargeInt));
    let mut k = V::ZERO;
    for h in out.iter_mut() {
        *h = f.response_at(&Bin::new_p::<P>(k * step));
        k += V::ONE;
    }
}

/// The group delay on [`freqz`]'s grid, in samples.
#[inline(always)]
#[thermite::no_panic]
pub fn group_delay_grid<V: TranscendentalMath + RealValue, F: GroupDelay<V> + ?Sized>(f: &F, out: &mut [V]) {
    group_delay_grid_p::<V, F, DefaultDspPolicy>(f, out);
}

/// [`group_delay_grid`] with math functions evaluated under policy `P`.
#[thermite::dispatch(V, outline)]
#[thermite::no_panic]
pub fn group_delay_grid_p<V: TranscendentalMath + RealValue, F: GroupDelay<V> + ?Sized, P: Policy>(f: &F, out: &mut [V]) {
    let step = V::PI / V::splat(<V::Element as FloatElement>::from_int(out.len() as thermite::LargeInt));
    let mut k = V::ZERO;
    for t in out.iter_mut() {
        *t = f.group_delay_at(&Bin::new_p::<P>(k * step));
        k += V::ONE;
    }
}

/// A cascade: the product of the responses.
#[thermite::no_panic_all]
impl<V: TranscendentalMath + RealValue, F: FrequencyResponse<V>, const N: usize> FrequencyResponse<V> for [F; N] {
    #[inline(always)]
    fn response_at(&self, bin: &Bin<V>) -> Complex<V> {
        let mut h = Complex::ONE;
        for i in 0..N {
            h *= self[i].response_at(bin);
        }
        h
    }
}

/// A cascade of two: the product of the responses.
#[thermite::no_panic_all]
impl<V: TranscendentalMath + RealValue, A: FrequencyResponse<V>, B: FrequencyResponse<V>> FrequencyResponse<V> for (A, B) {
    #[inline(always)]
    fn response_at(&self, bin: &Bin<V>) -> Complex<V> {
        self.0.response_at(bin) * self.1.response_at(bin)
    }
}
