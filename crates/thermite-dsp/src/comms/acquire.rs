//! Carrier acquisition: the M-th power (Viterbi and Viterbi) feedforward phase and
//! frequency estimators for M-PSK, and a frequency-locked loop for coarse frequency
//! pull-in.

use thermite::math::RealMathWithPolicy;
use thermite::math::policy::Policy;
use thermite::prelude::*;

use super::nco::Nco;
use super::ted::Iq;
use crate::policy::DefaultDspPolicy;

/// `$(re + j\,im)^M$` by repeated multiplication.
#[inline(always)]
#[thermite::no_panic]
fn cpow<V: FloatVector, const M: usize>(re: V, im: V) -> Iq<V> {
    let (mut r, mut i) = (re, im);
    let mut k = 1;
    while k < M {
        (r, i) = (r.mul_adde(re, -(i * im)), r.mul_adde(im, i * re));
        k += 1;
    }
    (r, i)
}

/// `sum_k y_k^M` and `sum_k y_k^M (y_{k-1}^M)^*` over a block (lanes = channels), up to a
/// positive factor per lane: the block is scaled so its largest component is 1, which keeps
/// the powers in range at any signal level.
#[thermite::dispatch(V, outline)]
#[thermite::no_panic]
fn mth_power_sums<V: FloatVector, const M: usize>(re: &[V], im: &[V]) -> (Iq<V>, Iq<V>) {
    let (mut sr, mut si) = (V::ZERO, V::ZERO);
    let (mut cr, mut ci) = (V::ZERO, V::ZERO);
    let mut prev = (V::ZERO, V::ZERO);
    let mut peak = V::MIN_POSITIVE;
    for (&r, &i) in re.iter().zip(im) {
        peak = peak.max(r.abs().max(i.abs()));
    }
    let scale = V::ONE / peak;
    for (&r, &i) in re.iter().zip(im) {
        let z = cpow::<V, M>(r * scale, i * scale);
        sr += z.0;
        si += z.1;
        // z conj(prev)
        cr = z.0.mul_adde(prev.0, z.1.mul_adde(prev.1, cr));
        ci = z.1.mul_adde(prev.0, z.0.nmul_adde(prev.1, ci));
        prev = z;
    }
    ((sr, si), (cr, ci))
}

/// The Viterbi and Viterbi feedforward carrier phase estimate for M-PSK, in cycles (A.
/// J. Viterbi and A. M. Viterbi, "Nonlinear estimation of PSK-modulated carrier phase
/// with application to burst digital transmission", IEEE Trans. Information Theory
/// 29(4), 1983, with the nonlinearity `$F(\rho) = \rho^M$`):
///
/// ```math
/// \hat\phi = \frac{1}{2\pi M} \arg \sum_k y_k^M ,
/// ```
///
/// which strips the modulation: every point of the constellation has the same M-th
/// power. The estimate is the rotation from the reference constellation, which is
/// `$e^{j 2\pi m / M}$` (BPSK `$\pm1$` for `M = 2`) except for `M = 4`, where it is QPSK
/// `$\pm1 \pm j$` (`$(\pm1 \pm j)^4 = -4$`: the sum is negated). It is ambiguous modulo
/// `$1/M$` cycles and lies in `$[-1/(2M), 1/(2M)]$`.
///
/// At high SNR, for complex Gaussian noise of variance `$\sigma^2$` per arm relative to
/// the symbol modulus (`$\sigma$` divided by `$|a|$`), `$y^M \propto e^{jM\phi}(1 + M n +
/// \binom{M}{2} n^2 + \dots)$` with `n` the rotated relative noise, and the estimate is
/// unbiased with
///
/// ```math
/// \operatorname{var}\hat\phi \approx \frac{\sigma^2 + (M - 1)^2 \sigma^4}{(2\pi)^2 N},
/// ```
///
/// the known-data bound `$\sigma^2 / N$` (radians) plus the squaring loss of the
/// `$n^2$` term (the odd cross terms vanish).
///
/// # Panics
///
/// If `re` and `im` differ in length.
#[thermite::dispatch(V, outline)]
pub fn mth_power_phase_p<V: RealMathWithPolicy, P: Policy, const M: usize>(re: &[V], im: &[V]) -> V {
    assert_eq!(re.len(), im.len(), "re and im lengths differ");
    let ((sr, si), _) = mth_power_sums::<V, M>(re, im);
    let (sr, si) = if M == 4 { (-sr + V::ZERO, -si + V::ZERO) } else { (sr, si) };
    si.atan2_p::<P>(sr) / (V::PI + V::PI) / V::splat(V::Element::from_int(M as thermite::LargeInt))
}

/// [`mth_power_phase_p`] under [`DefaultDspPolicy`].
#[inline(always)]
pub fn mth_power_phase<V: RealMathWithPolicy, const M: usize>(re: &[V], im: &[V]) -> V {
    mth_power_phase_p::<V, DefaultDspPolicy, M>(re, im)
}

/// The feedforward frequency estimate in cycles per sample from the M-th power: the
/// argument of the lag-one correlation of `$z_k = y_k^M$`,
///
/// ```math
/// \hat f = \frac{1}{2\pi M} \arg \sum_k z_k z_{k-1}^* ,
/// ```
///
/// exact for noiseless M-PSK at one sample per symbol while `$|M f| < 1/2$` (the
/// unambiguous range `$|f| < 1/(2M)$`). The modulation cancels in `$z_k z_{k-1}^*$`.
///
/// # Panics
///
/// If `re` and `im` differ in length.
#[thermite::dispatch(V, outline)]
pub fn mth_power_frequency_p<V: RealMathWithPolicy, P: Policy, const M: usize>(re: &[V], im: &[V]) -> V {
    assert_eq!(re.len(), im.len(), "re and im lengths differ");
    let (_, (cr, ci)) = mth_power_sums::<V, M>(re, im);
    ci.atan2_p::<P>(cr) / (V::PI + V::PI) / V::splat(V::Element::from_int(M as thermite::LargeInt))
}

/// [`mth_power_frequency_p`] under [`DefaultDspPolicy`].
#[inline(always)]
pub fn mth_power_frequency<V: RealMathWithPolicy, const M: usize>(re: &[V], im: &[V]) -> V {
    mth_power_frequency_p::<V, DefaultDspPolicy, M>(re, im)
}

/// A first-order frequency-locked loop for M-PSK (or an unmodulated carrier, `M = 1`):
/// each sample is derotated by an [`Nco`], raised to the M-th power to strip the
/// modulation, and the rotation between consecutive powers is the frequency error,
///
/// ```math
/// e_n = \frac{1}{2\pi M} \arg\left(z_n z_{n-1}^*\right), \qquad
/// \hat f_{n+1} = \hat f_n + K e_n ,
/// ```
///
/// the arctangent form of the cross-product discriminator (F. M. Gardner, "Phaselock
/// Techniques", 3rd ed., Wiley 2005, ch. 8; F. D. Natali, "AFC tracking algorithms",
/// IEEE Trans. Communications 32(8), 1984). Its S-curve is exactly the wrapped frequency
/// offset, `$S(\Delta f) = \Delta f$` for `$|\Delta f| < 1/(2M)$` cycles per sample (the
/// pull-in range), independent of amplitude, so on noiseless data the offset decays
/// exactly as `$(1 - K)^n$`. Use it to bring a [`Pll`](super::Pll) or
/// [`CarrierLoop`](super::CarrierLoop) inside its own pull-in range. With white phase
/// noise of variance `$\sigma_\phi^2$` (cycles) on each `$\arg z_n / M$`, the
/// discriminator noise is its first difference, and the estimate's variance is
/// `$\sigma_\phi^2 K^2 (1 + K/(2 - K)) = 2K^2 \sigma_\phi^2 / (2 - K)$`.
#[derive(Clone, Copy)]
pub struct Fll<V: FloatVectorWithBits, const M: usize> {
    nco: Nco<V>,
    freq: V,
    gain: V,
    prev: Iq<V>,
    freq0: V,
}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits + RealMathWithPolicy, const M: usize> Fll<V, M> {
    /// A loop starting at `freq` cycles per sample with gain `gain` in `(0, 1]` (1 jumps
    /// to the measured frequency in one step).
    #[inline(always)]
    pub fn new(freq: V, gain: V) -> Self {
        Self {
            nco: Nco::new(freq, V::ZERO),
            freq,
            gain,
            prev: (V::ZERO, V::ZERO),
            freq0: freq,
        }
    }

    /// The frequency estimate in cycles per sample.
    #[inline(always)]
    pub fn frequency(&self) -> V {
        self.freq
    }

    /// The oscillator.
    #[inline(always)]
    pub fn nco(&self) -> &Nco<V> {
        &self.nco
    }

    /// Derotates `re + j im`, measures the frequency error (zero on the first sample)
    /// and updates. Returns the derotated sample and the error in cycles per sample.
    #[inline(always)]
    pub fn tick_p<P: Policy>(&mut self, re: V, im: V) -> (V, V, V) {
        let (c, s) = self.nco.cos_sin_p::<P>();
        let yr = re.mul_adde(c, im * s);
        let yi = im.mul_adde(c, -(re * s));
        // Only the angle of the power matters: scale the larger component to 1, so neither the
        // power nor the product of two leaves the range. The floor keeps silence at 0.
        let peak = yr.abs().max(yi.abs()).max(V::MIN_POSITIVE);
        let z = cpow::<V, M>(yr / peak, yi / peak);
        let (pr, pi) = self.prev;
        // `+ ZERO` turns a -0 product sum into +0 so the first sample reads exactly 0.
        let xr = z.0.mul_adde(pr, z.1 * pi) + V::ZERO;
        let xi = z.1.mul_adde(pr, -(z.0 * pi)) + V::ZERO;
        let e = xi.atan2_p::<P>(xr) / (V::PI + V::PI) / V::splat(V::Element::from_int(M as thermite::LargeInt));
        self.prev = z;
        self.freq = self.gain.mul_adde(e, self.freq);
        self.nco.set_frequency(self.freq);
        self.nco.step();
        (yr, yi, e)
    }

    /// [`tick_p`](Self::tick_p) under [`DefaultDspPolicy`].
    #[inline(always)]
    pub fn tick(&mut self, re: V, im: V) -> (V, V, V) {
        self.tick_p::<DefaultDspPolicy>(re, im)
    }

    /// Back to the initial frequency and phase.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.freq = self.freq0;
        self.nco.set_frequency(self.freq0);
        self.nco.reset();
        self.prev = (V::ZERO, V::ZERO);
    }
}
