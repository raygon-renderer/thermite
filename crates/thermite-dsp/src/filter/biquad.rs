//! Biquad sections and their coefficient designs.

use thermite::math::TranscendentalMath;
use thermite::math::policy::Policy;
use thermite::prelude::*;

use crate::math::flush;
use super::{Svf, SvfCoefs};
use crate::node::{Node, Settle};

/// Biquad coefficients in normalized form:
///
/// ```math
/// H(z) = \frac{b_0 + b_1 z^{-1} + b_2 z^{-2}}{1 + a_1 z^{-1} + a_2 z^{-2}}.
/// ```
///
/// Designs take the sample rate and frequencies in Hz, and the cookbook ones follow the
/// Audio EQ Cookbook (<https://www.w3.org/TR/audio-eq-cookbook/>). Storage `S` is a scalar
/// (one design for every lane) or a vector (one per lane). See the
/// [module docs](crate::filter#coefficient-storage).
#[derive(Debug, Clone, Copy, thermite::Promote)]
pub struct BiquadCoefs<S> {
    /// Feedback coefficient of `$z^{-1}$`.
    pub a1: S,
    /// Feedback coefficient of `$z^{-2}$`.
    pub a2: S,
    /// Feedforward gain of the current input.
    pub b0: S,
    /// Feedforward coefficient of `$z^{-1}$`.
    pub b1: S,
    /// Feedforward coefficient of `$z^{-2}$`.
    pub b2: S,
}

coefs_storage!(BiquadCoefs { a1, a2, b0, b1, b2 });

#[thermite::no_panic_all]
impl<S> BiquadCoefs<S> {
    /// Arbitrary coefficients.
    #[inline(always)]
    pub fn arbitrary(a1: S, a2: S, b0: S, b1: S, b2: S) -> Self {
        Self { a1, a2, b0, b1, b2 }
    }
}

designs! {
    BiquadCoefs: TranscendentalMath;
    /// Butterworth lowpass. `cutoff` is the -3 dB point.
    butter_lowpass / butter_lowpass_v => build_butter_lowpass(sample_rate: A, cutoff: B) -> coefs;
    /// Constant-gain bandpass resonator: the overall gain does not depend on the
    /// bandwidth `center / q`.
    resonator / resonator_v => build_resonator(sample_rate: A, center: B, q: C) -> coefs;
    /// Cookbook lowpass with resonance `q`.
    lowpass / lowpass_v => build_lowpass(sample_rate: A, cutoff: B, q: C) -> coefs;
    /// Cookbook highpass with resonance `q`.
    highpass / highpass_v => build_highpass(sample_rate: A, cutoff: B, q: C) -> coefs;
    /// Cookbook bell (peaking) equalizer: amplitude `gain` at `center` (`gain > 0`).
    bell / bell_v => build_bell(sample_rate: A, center: B, q: C, gain: D) -> coefs;
    /// The `q` of a cookbook design spanning `octaves` between its band edges at
    /// `center` Hz: `$1 / (2 \sinh(\frac{\ln 2}{2} \cdot \text{octaves} \cdot
    /// \frac{\omega_0}{\sin \omega_0}))$` (bandpass and notch: the -3 dB edges, bell:
    /// the half-gain edges in dB).
    bandwidth_q / bandwidth_q_v => build_bandwidth_q(sample_rate: A, center: B, octaves: C) -> value;
    /// Cookbook bandpass at unit peak gain: `$\frac{\alpha (1 - z^{-2})}{a_0 + a_1
    /// z^{-1} + a_2 z^{-2}}$`, gain 1 at `center`.
    bandpass / bandpass_v => build_bandpass(sample_rate: A, center: B, q: C) -> coefs;
    /// Cookbook notch: zero gain at `center`, unity far from it.
    notch / notch_v => build_notch(sample_rate: A, center: B, q: C) -> coefs;
    /// Cookbook allpass: unit gain everywhere, phase `-pi` at `center`.
    allpass / allpass_v => build_allpass(sample_rate: A, center: B, q: C) -> coefs;
    /// Cookbook low shelf: amplitude `gain` (`> 0`) at DC, unity at Nyquist. `q =
    /// 1/sqrt(2)` is the steepest shelf without overshoot.
    lowshelf / lowshelf_v => build_lowshelf(sample_rate: A, cutoff: B, q: C, gain: D) -> coefs;
    /// Cookbook high shelf: amplitude `gain` (`> 0`) at Nyquist, unity at DC.
    highshelf / highshelf_v => build_highshelf(sample_rate: A, cutoff: B, q: C, gain: D) -> coefs;
    /// Fourth-order Butterworth bandpass on `lo...hi` Hz as two sections in series
    /// (scipy's `butter(2, [lo, hi], 'bandpass')`): the second-order Butterworth lowpass
    /// prototype through the lowpass-to-bandpass transform, then the bilinear transform
    /// with both edges prewarped. The magnitude is
    ///
    /// ```math
    /// |H|^2 = \frac{1}{1 + \left(\frac{w^2 - w_0^2}{w\,b}\right)^4},
    /// \quad w = \tan\frac{\omega}{2},\ w_0^2 = w_l w_h,\ b = w_h - w_l,
    /// ```
    ///
    /// with `w_l`, `w_h` the prewarped edges, so both edges are -3 dB.
    ///
    /// Each prototype pole `p` gives the analog poles `s` of `$s^2 - p b s + w_0^2$`.
    /// `p =(-1 + j) / sqrt(2)` gives one pole of each section and its conjugate the
    /// other. A section is `$b s / (s^2 + a_1 s + a_0)$` with `a_1 = -2 Re s`, `a_0 =
    /// |s|^2`, and `s = (1 - z^-1) / (1 + z^-1)` maps it to `$b (1 - z^{-2})` over
    /// `$(1 + a_1 + a_0) + 2 (a_0 - 1) z^{-1} + (1 - a_1 + a_0) z^{-2}$`.
    butter_bandpass / butter_bandpass_v => build_butter_bandpass(sample_rate: A, lo: B, hi: C) -> pair;
}

#[thermite::no_panic_all]
impl<V: TranscendentalMath> BiquadCoefs<V> {
    #[inline(always)]
    fn build_butter_lowpass(sample_rate: V, cutoff: V) -> Self {
        let f = (cutoff * V::PI / sample_rate).tan();
        let ff = f * f;
        let a0r = V::ONE / (V::SQRT_2.mul_adde(f, V::ONE) + ff);
        let a1 = (ff - V::ONE) * V::TWO * a0r;
        let a2 = (V::SQRT_2.nmul_adde(f, V::ONE) + ff) * a0r;
        let b0 = ff * a0r;
        Self {
            a1,
            a2,
            b0,
            b1: b0 + b0,
            b2: b0,
        }
    }

    #[inline(always)]
    fn build_resonator(sample_rate: V, center: V, q: V) -> Self {
        let r = (-V::PI * center / (q * sample_rate)).exp();
        let a1 = -V::TWO * r * (V::TAU * center / sample_rate).cos();
        let a2 = r * r;
        let b0 = (V::ONE - a2).sqrt() * V::HALF;
        Self {
            a1,
            a2,
            b0,
            b1: V::ZERO,
            b2: -b0,
        }
    }

    #[inline(always)]
    fn build_lowpass(sample_rate: V, cutoff: V, q: V) -> Self {
        let (sin, beta) = (V::TAU * cutoff / sample_rate).sin_cos();
        let alpha = sin / (q + q);
        let a0r = V::ONE / (V::ONE + alpha);
        let b1 = (V::ONE - beta) * a0r;
        let b0 = b1 * V::HALF;
        Self {
            a1: -V::TWO * beta * a0r,
            a2: (V::ONE - alpha) * a0r,
            b0,
            b1,
            b2: b0,
        }
    }

    #[inline(always)]
    fn build_highpass(sample_rate: V, cutoff: V, q: V) -> Self {
        let (sin, beta) = (V::TAU * cutoff / sample_rate).sin_cos();
        let alpha = sin / (q + q);
        let a0r = V::ONE / (V::ONE + alpha);
        let b0 = (V::ONE + beta) * V::HALF * a0r;
        Self {
            a1: -V::TWO * beta * a0r,
            a2: (V::ONE - alpha) * a0r,
            b0,
            b1: -(V::ONE + beta) * a0r,
            b2: b0,
        }
    }

    #[inline(always)]
    fn build_bell(sample_rate: V, center: V, q: V, gain: V) -> Self {
        let (sin, beta) = (V::TAU * center / sample_rate).sin_cos();
        let alpha = sin / (q + q);
        let a = gain.sqrt();
        let a0r = V::ONE / (V::ONE + alpha / a);
        let a1 = -V::TWO * beta * a0r;
        Self {
            a1,
            a2: (V::ONE - alpha / a) * a0r,
            b0: alpha.mul_adde(a, V::ONE) * a0r,
            b1: a1,
            b2: alpha.nmul_adde(a, V::ONE) * a0r,
        }
    }

    #[inline(always)]
    fn build_bandwidth_q(sample_rate: V, center: V, octaves: V) -> V {
        let w0 = V::TAU * center / sample_rate;
        let u = V::LN_2 * V::HALF * octaves * w0 / w0.sin();
        V::ONE / (u.sinh() * V::TWO)
    }

    /// `(alpha, cos w0)` of a cookbook design, `alpha = sin w0 / 2q`.
    #[inline(always)]
    fn cookbook(sample_rate: V, center: V, q: V) -> (V, V) {
        let (sin, cos) = (V::TAU * center / sample_rate).sin_cos();
        (sin / (q + q), cos)
    }

    #[inline(always)]
    fn build_bandpass(sample_rate: V, center: V, q: V) -> Self {
        let (alpha, cos) = Self::cookbook(sample_rate, center, q);
        let a0r = V::ONE / (V::ONE + alpha);
        Self {
            a1: -V::TWO * cos * a0r,
            a2: (V::ONE - alpha) * a0r,
            b0: alpha * a0r,
            b1: V::ZERO,
            b2: -alpha * a0r,
        }
    }

    #[inline(always)]
    fn build_notch(sample_rate: V, center: V, q: V) -> Self {
        let (alpha, cos) = Self::cookbook(sample_rate, center, q);
        let a0r = V::ONE / (V::ONE + alpha);
        let a1 = -V::TWO * cos * a0r;
        Self {
            a1,
            a2: (V::ONE - alpha) * a0r,
            b0: a0r,
            b1: a1,
            b2: a0r,
        }
    }

    #[inline(always)]
    fn build_allpass(sample_rate: V, center: V, q: V) -> Self {
        let (alpha, cos) = Self::cookbook(sample_rate, center, q);
        let a0r = V::ONE / (V::ONE + alpha);
        let a1 = -V::TWO * cos * a0r;
        let a2 = (V::ONE - alpha) * a0r;
        Self {
            a1,
            a2,
            b0: a2,
            b1: a1,
            b2: V::ONE,
        }
    }

    #[inline(always)]
    fn build_lowshelf(sample_rate: V, cutoff: V, q: V, gain: V) -> Self {
        let (alpha, cos) = Self::cookbook(sample_rate, cutoff, q);
        let a = gain.sqrt();
        let (ap, am) = (a + V::ONE, a - V::ONE);
        let s = V::TWO * a.sqrt() * alpha;
        let a0r = V::ONE / (am.mul_adde(cos, ap) + s);
        Self {
            a1: -V::TWO * ap.mul_adde(cos, am) * a0r,
            a2: (am.mul_adde(cos, ap) - s) * a0r,
            b0: a * (am.nmul_adde(cos, ap) + s) * a0r,
            b1: V::TWO * a * ap.nmul_adde(cos, am) * a0r,
            b2: a * (am.nmul_adde(cos, ap) - s) * a0r,
        }
    }

    #[inline(always)]
    fn build_highshelf(sample_rate: V, cutoff: V, q: V, gain: V) -> Self {
        let (alpha, cos) = Self::cookbook(sample_rate, cutoff, q);
        let a = gain.sqrt();
        let (ap, am) = (a + V::ONE, a - V::ONE);
        let s = V::TWO * a.sqrt() * alpha;
        let a0r = V::ONE / (am.nmul_adde(cos, ap) + s);
        Self {
            a1: V::TWO * ap.nmul_adde(cos, am) * a0r,
            a2: (am.nmul_adde(cos, ap) - s) * a0r,
            b0: a * (am.mul_adde(cos, ap) + s) * a0r,
            b1: -V::TWO * a * ap.mul_adde(cos, am) * a0r,
            b2: a * (am.mul_adde(cos, ap) - s) * a0r,
        }
    }

    #[inline(always)]
    fn build_butter_bandpass(sample_rate: V, lo: V, hi: V) -> [Self; 2] {
        let wl = (V::PI * lo / sample_rate).tan();
        let wh = (V::PI * hi / sample_rate).tan();
        let b = wh - wl;
        // sqrt(p^2 b^2 - 4 w0^2) with p^2 = -j: the root of -4 w0^2 - j b^2 with a
        // negative imaginary part.
        let (dr, di) = (-V::TWO * V::TWO * wl * wh, -b * b);
        let r = dr.mul_adde(dr, di * di).sqrt();
        let qr = ((r + dr) * V::HALF).sqrt();
        let qi = -((r - dr) * V::HALF).sqrt();
        let pb = b * V::FRAC_1_SQRT_2;
        // s = (p b +- q) / 2 with p b = (-pb, pb).
        [
            Self::bandpass_section(b, (qr - pb) * V::HALF, (pb + qi) * V::HALF),
            Self::bandpass_section(b, -(pb + qr) * V::HALF, (pb - qi) * V::HALF),
        ]
    }

    /// The bilinear transform of `b s / ((s - p)(s - conj p))`, `p = sr + j si`.
    #[inline(always)]
    fn bandpass_section(b: V, sr: V, si: V) -> Self {
        let a1 = -V::TWO * sr;
        let a0 = sr.mul_adde(sr, si * si);
        let d = V::ONE / (V::ONE + a1 + a0);
        Self {
            a1: V::TWO * (a0 - V::ONE) * d,
            a2: (V::ONE - a1 + a0) * d,
            b0: b * d,
            b1: V::ZERO,
            b2: -b * d,
        }
    }
}

/// Second-order IIR section in normalized Direct Form I, see
/// [`BiquadCoefs`]. Direct Form I keeps the input history, so coefficients can change
/// between samples without a jump in the internal state. Runs in `V` with coefficients
/// stored as `S` (scalar or per lane).
#[derive(Debug, Clone, Copy)]
pub struct Biquad<V, S = V> {
    /// Coefficients, replaceable between samples.
    pub coefs: BiquadCoefs<S>,
    x1: V,
    x2: V,
    y1: V,
    y2: V,
}

#[thermite::no_panic_all]
impl<V: FloatVector, S: Copy> Biquad<V, S> {
    /// A section at rest.
    #[inline(always)]
    pub fn new(coefs: BiquadCoefs<S>) -> Self {
        Self {
            coefs,
            x1: V::ZERO,
            x2: V::ZERO,
            y1: V::ZERO,
            y2: V::ZERO,
        }
    }

    /// Clears the state, keeping the coefficients.
    #[inline(always)]
    pub fn reset(&mut self) {
        *self = Self::new(self.coefs);
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> Biquad<V> {
    /// This section as an [`Svf`] with the same transfer function
    /// ([`SvfCoefs::from_biquad`]) and a state that continues the same output: the
    /// well-conditioned form for low cutoffs, and the one with a time-parallel
    /// [`LinearSystem`](crate::linear::LinearSystem) form.
    ///
    /// The history maps to the transposed direct form state `$s_1 = b_1 x_1 + b_2 x_2 -
    /// \alpha_1 y_1 - \alpha_2 y_2$`, `$s_2 = b_2 x_1 - \alpha_2 y_1$`, which the SVF state
    /// `v` reproduces when `$s_1 = C v$` and `$s_2 - (1 + \alpha_1) s_1 = C (A - I) v$`: a
    /// 2 x 2 solve whose conditioning degrades as the poles approach `z = 1` or the
    /// numerator cancels a pole (then the state is not observable and comes out
    /// non-finite). For a section at rest the state is exactly zero.
    #[inline(always)]
    pub fn to_svf(&self) -> Svf<V> {
        let b = &self.coefs;
        let c = SvfCoefs::from_biquad(b);
        let s1 = b.b1.mul_adde(self.x1, b.b2.mul_adde(self.x2, b.a1.nmul_adde(self.y1, -(b.a2 * self.y2))));
        let s2 = b.b2.mul_adde(self.x1, -(b.a2 * self.y1));
        let r2 = (V::ONE + b.a1).nmul_adde(s1, s2);
        // C and C (A - I) of the SVF's state space.
        let c0 = c.m1.mul_adde(c.a1, c.m2 * c.a2);
        let c1 = c.m2.mul_adde(V::ONE - c.a3, -(c.m1 * c.a2));
        let d0 = (c0.mul_adde(c.a1 - V::ONE, c1 * c.a2)) * V::TWO;
        let d1 = -(c0.mul_adde(c.a2, c1 * c.a3) * V::TWO);
        let zero = (s1.cmp_eq(V::ZERO)) & (r2.cmp_eq(V::ZERO));
        let det = c0.mul_adde(d1, -(c1 * d0));
        let v1 = zero.select(V::ZERO, s1.mul_adde(d1, -(c1 * r2)) / det);
        let v2 = zero.select(V::ZERO, c0.mul_adde(r2, -(d0 * s1)) / det);
        Svf::with_state(c, v1, v2)
    }
}

// Sections at rest from each `BiquadCoefs` design, parameters as there.
filter_designs! {
    Biquad, BiquadCoefs: TranscendentalMath;
    lowpass / lowpass_v (sample_rate: A, cutoff: B, q: C);
    highpass / highpass_v (sample_rate: A, cutoff: B, q: C);
    butter_lowpass / butter_lowpass_v (sample_rate: A, cutoff: B);
    resonator / resonator_v (sample_rate: A, center: B, q: C);
    bell / bell_v (sample_rate: A, center: B, q: C, gain: D);
    bandpass / bandpass_v (sample_rate: A, center: B, q: C);
    notch / notch_v (sample_rate: A, center: B, q: C);
    allpass / allpass_v (sample_rate: A, center: B, q: C);
    lowshelf / lowshelf_v (sample_rate: A, cutoff: B, q: C, gain: D);
    highshelf / highshelf_v (sample_rate: A, cutoff: B, q: C, gain: D);
}

/// `$y = (b_0 + b_1 + b_2) x / (1 + a_1 + a_2)$`. The denominator cancels for poles near
/// `z = 1` (low cutoffs): settle a [`Biquad::to_svf`] instead there.
#[thermite::no_panic_all]
impl<V: FloatVector, S: IntoVector<V>> Settle<V> for Biquad<V, S> {
    #[inline(always)]
    fn settle(&mut self, x: V) -> V {
        let c: BiquadCoefs<V> = self.coefs.into_vector();
        let y = (c.b0 + c.b1 + c.b2) * x / ((V::ONE + c.a1) + c.a2);
        self.x1 = x;
        self.x2 = x;
        self.y1 = y;
        self.y2 = y;
        y
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector, S: IntoVector<V>> Node<V> for Biquad<V, S> {
    // y1 -> y0 is one FMA (the feedforward part and y2 come first).
    const LATENCY: usize = 4;
    const FMA_OPS: usize = 5;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        let c: BiquadCoefs<V> = self.coefs.into_vector();
        let ff = c.b2.mul_adde(self.x2, c.b1.mul_adde(self.x1, c.b0 * x));
        let y = flush::<V, P>(c.a1.nmul_adde(self.y1, c.a2.nmul_adde(self.y2, ff)));
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }

    #[inline(always)]
    fn reset(&mut self) {
        Biquad::reset(self);
    }
}
