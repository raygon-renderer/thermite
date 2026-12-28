//! Andrew Simper's trapezoidal state-variable filter and its coefficient designs.

use thermite::generic_array::GenericArray;
use thermite::generic_array::typenum::{U1, U2};
use thermite::math::TranscendentalMath;
use thermite::math::policy::Policy;
use thermite::const_splat;
use thermite::prelude::*;

use crate::linear::{LinearSystem, StateSpace};
use crate::math::flush_n;
use crate::node::{Node, Settle};

/// Coefficients of a [`Svf`]: the integrator gains and the output mix.
///
/// With `g` the prewarped integrator gain and `k = 1/Q`, the filter computes a band
/// output `$v_1 = H_b x$` and a low output `$v_2 = H_l x$`, the bilinear transforms of
///
/// ```math
/// H_b(s) = \frac{s}{s^2 + k s + 1}, \qquad H_l(s) = \frac{1}{s^2 + k s + 1},
/// ```
///
/// and returns `$m_0 x + m_1 v_1 + m_2 v_2$`. The mix picks the response, per lane.
/// Every design takes the sample rate and frequencies in Hz (`cutoff < sample_rate /
/// 2`), and `gain` is an amplitude gain (`gain > 0`). Storage `S` is a scalar (one design
/// for every lane) or a vector (one per lane). See the
/// [module docs](crate::filter#coefficient-storage).
#[derive(Debug, Clone, Copy, thermite::Promote)]
pub struct SvfCoefs<S> {
    /// Integrator gain `g` (prewarped `$\tan(\pi f_c / f_s)$` for the standard designs).
    pub g: S,
    /// Damping `k` (`1/Q` for the standard designs).
    pub k: S,
    /// Simper's `$a_1 = 1 / (1 + g (g + k))$`.
    pub a1: S,
    /// `$a_2 = g a_1$`.
    pub a2: S,
    /// `$a_3 = g a_2$`.
    pub a3: S,
    /// Mix of the input.
    pub m0: S,
    /// Mix of the band output `$v_1$`.
    pub m1: S,
    /// Mix of the low output `$v_2$`.
    pub m2: S,
}

coefs_storage!(SvfCoefs { g, k, a1, a2, a3, m0, m1, m2 });

designs! {
    SvfCoefs: FloatVector;
    /// General form: integrator gain `g`, damping `k` and output mix.
    general / general_v => build_general(g: A, k: B, m0: C, m1: D, m2: E) -> coefs;
}

designs! {
    SvfCoefs: TranscendentalMath;
    /// Lowpass, `$1 / (s^2 + k s + 1)$`.
    lowpass / lowpass_v => build_lowpass(sample_rate: A, cutoff: B, q: C) -> coefs;
    /// Highpass, `$s^2 / (s^2 + k s + 1)$`.
    highpass / highpass_v => build_highpass(sample_rate: A, cutoff: B, q: C) -> coefs;
    /// Bandpass, `$s / (s^2 + k s + 1)$`: gain `q` at the center (fundsp's
    /// convention, scale by `1/q` for unit peak gain).
    bandpass / bandpass_v => build_bandpass(sample_rate: A, center: B, q: C) -> coefs;
    /// Notch, `$(s^2 + 1) / (s^2 + k s + 1)$`.
    notch / notch_v => build_notch(sample_rate: A, center: B, q: C) -> coefs;
    /// Notch at `center` whose -3 dB points are exactly `bandwidth` Hz apart on the digital
    /// response: `scipy.signal.iirnotch(w0, Q)` (MATLAB's `iirnotch`) with `bandwidth =
    /// center / Q`, as an SVF.
    notch_bw / notch_bw_v => build_notch_bw(sample_rate: A, center: B, bandwidth: C) -> coefs;
    /// Unit-peak bandpass at `center` whose -3 dB points are exactly `bandwidth` Hz apart on
    /// the digital response: `scipy.signal.iirpeak(w0, Q)` with `bandwidth = center / Q`.
    bandpass_bw / bandpass_bw_v => build_bandpass_bw(sample_rate: A, center: B, bandwidth: C) -> coefs;
    /// Peak (highpass minus lowpass), `$(s^2 - 1) / (s^2 + k s + 1)$`.
    peak / peak_v => build_peak(sample_rate: A, center: B, q: C) -> coefs;
    /// Allpass, `$(s^2 - k s + 1) / (s^2 + k s + 1)$`.
    allpass / allpass_v => build_allpass(sample_rate: A, center: B, q: C) -> coefs;
    /// Bell equalizer: amplitude `gain` at `center`, unity far from it.
    bell / bell_v => build_bell(sample_rate: A, center: B, q: C, gain: D) -> coefs;
    /// Low shelf: amplitude `gain` below `cutoff`, unity above.
    lowshelf / lowshelf_v => build_lowshelf(sample_rate: A, cutoff: B, q: C, gain: D) -> coefs;
    /// High shelf: amplitude `gain` above `cutoff`, unity below.
    highshelf / highshelf_v => build_highshelf(sample_rate: A, cutoff: B, q: C, gain: D) -> coefs;
}

#[thermite::no_panic_all]
impl<V: FloatVector> SvfCoefs<V> {
    #[inline(always)]
    fn build_general(g: V, k: V, m0: V, m1: V, m2: V) -> Self {
        let a1 = V::ONE / g.mul_adde(g + k, V::ONE);
        let a2 = g * a1;
        let a3 = g * a2;
        Self {
            g,
            k,
            a1,
            a2,
            a3,
            m0,
            m1,
            m2,
        }
    }

    /// Linear interpolation of the design parameters `g`, `k` and the mix toward
    /// `target` by `t` (0...1), with the `a` coefficients recomputed from them, so every
    /// intermediate filter is a valid SVF (stable for `g, k > 0`).
    #[inline(always)]
    pub fn lerp(&self, target: &Self, t: V) -> Self {
        Self::build_general(
            t.mix(self.g, target.g),
            t.mix(self.k, target.k),
            t.mix(self.m0, target.m0),
            t.mix(self.m1, target.m1),
            t.mix(self.m2, target.m2),
        )
    }

    /// Lowpass-to-highpass morph through the unit-peak bandpass, with Bernstein weights
    /// in `morph = m` (0...1):
    ///
    /// ```math
    /// H(s) = \frac{(1 - m)^2 + 2 m (1 - m) k s + m^2 s^2}{s^2 + k s + 1},
    /// ```
    ///
    /// so `m = 0` is the lowpass and `m = 1` the highpass, and the weights sum to 1.
    #[inline(always)]
    pub fn morph(g: V, k: V, morph: V) -> Self {
        let lo = V::ONE - morph;
        let band = (lo * morph) * (k + k);
        let hi = morph * morph;
        // H = m0 + m1 Hb + m2 Hl with Hb = s / D, Hl = 1 / D: hi s^2 = hi (D - k s - 1).
        Self::build_general(g, k, hi, band - hi * k, lo * lo - hi)
    }

    /// The biquad with the same transfer function (the inverse of
    /// [`from_biquad`](Self::from_biquad)): feedback `$\alpha_1 = 2 (a_3 - a_1)$`,
    /// `$\alpha_2 = 1 - 2 k a_2$`, feedforward `$b_0 = m_0 + m_1 a_2 + m_2 a_3$`, `$b_1 = m_0
    /// \alpha_1 + 2 m_2 a_3$`, `$b_2 = m_0 \alpha_2 - m_1 a_2 + m_2 a_3$`.
    ///
    /// For interop (scipy-style second-order sections, other libraries): near DC the
    /// direct form puts its poles within rounding of `z = 1`, so keep running the SVF.
    #[inline(always)]
    pub fn to_biquad(&self) -> crate::filter::BiquadCoefs<V> {
        let a1 = (self.a3 - self.a1) * V::TWO;
        let a2 = (self.k + self.k).nmul_adde(self.a2, V::ONE);
        let (p, q) = (self.m1 * self.a2, self.m2 * self.a3);
        crate::filter::BiquadCoefs {
            a1,
            a2,
            b0: self.m0 + p + q,
            b1: self.m0.mul_adde(a1, q + q),
            b2: self.m0.mul_adde(a2, q - p),
        }
    }

    /// The SVF with the same transfer function as a stable biquad.
    ///
    /// The bilinear SVF has denominator `$(1 + k g + g^2) + 2 (g^2 - 1) z^{-1} + (1 - k g +
    /// g^2) z^{-2}$`, so `$a_1 = (1 - \alpha_1 + \alpha_2) / 4$` and `$a_3 = (1 + \alpha_1 +
    /// \alpha_2) / 4$` for the biquad's feedback `$\alpha_1, \alpha_2$`. The mix follows
    /// from the numerator at `$z = -1$` and its `$z^{-1}$` term. Near DC the biquad's poles
    /// crowd `z = 1` and its direct form loses them to rounding, while the SVF keeps the
    /// small `g` explicit: `$1 + \alpha_1 + \alpha_2$` and `$1 - \alpha_2$` are exact there.
    ///
    /// Requires a stable biquad (`$|\alpha_2| < 1$`, `$1 \pm \alpha_1 + \alpha_2 > 0$`).
    #[inline(always)]
    pub fn from_biquad(b: &crate::filter::BiquadCoefs<V>) -> Self {
        let quarter: V = const_splat!(ratio <V::Element>: 1 / 4);
        let half: V = const_splat!(ratio <V::Element>: 1 / 2);
        let a1 = ((V::ONE - b.a1) + b.a2) * quarter;
        let a3 = ((V::ONE + b.a1) + b.a2) * quarter;
        let a2 = (a1 * a3).sqrt();
        let g = a2 / a1;
        let k = (V::ONE - b.a2) / (a2 + a2);
        // Numerator: b0 = m0 + p + q, b1 = m0 alpha1 + 2 q, b2 = m0 alpha2 - p + q,
        // with p = m1 a2, q = m2 a3. At z = -1, b0 - b1 + b2 = 4 a1 m0.
        let m0 = ((b.b0 - b.b1) + b.b2) * quarter / a1;
        let q = b.a1.nmul_adde(m0, b.b1) * half;
        let p = (b.b0 - m0) - q;
        Self {
            g,
            k,
            a1,
            a2,
            a3,
            m0,
            m1: p / a2,
            m2: q / a3,
        }
    }
}

#[thermite::no_panic_all]
impl<V: TranscendentalMath> SvfCoefs<V> {
    /// `g = tan(pi cutoff / sample_rate)`: puts the analog cutoff exactly at `cutoff`.
    #[inline(always)]
    fn prewarp(sample_rate: V, cutoff: V) -> V {
        (V::PI * cutoff / sample_rate).tan()
    }

    #[inline(always)]
    fn build_lowpass(sample_rate: V, cutoff: V, q: V) -> Self {
        Self::build_general(Self::prewarp(sample_rate, cutoff), V::ONE / q, V::ZERO, V::ZERO, V::ONE)
    }

    #[inline(always)]
    fn build_highpass(sample_rate: V, cutoff: V, q: V) -> Self {
        let k = V::ONE / q;
        Self::build_general(Self::prewarp(sample_rate, cutoff), k, V::ONE, -k, -V::ONE)
    }

    #[inline(always)]
    fn build_bandpass(sample_rate: V, center: V, q: V) -> Self {
        Self::build_general(Self::prewarp(sample_rate, center), V::ONE / q, V::ZERO, V::ONE, V::ZERO)
    }

    #[inline(always)]
    fn build_notch(sample_rate: V, center: V, q: V) -> Self {
        let k = V::ONE / q;
        Self::build_general(Self::prewarp(sample_rate, center), k, V::ONE, -k, V::ZERO)
    }

    /// The damping for a digital -3 dB bandwidth of exactly `bandwidth` Hz about `center`:
    /// with `$\omega_0 = 2\pi f_0 / f_s$` and `$\beta = \tan(\pi B / f_s)$`, `$k = 2 \beta /
    /// \sin\omega_0$`. (The bilinear map squeezes a bandwidth set in the analog domain, and this
    /// one is measured on the digital response.)
    #[inline(always)]
    fn bandwidth_k(sample_rate: V, center: V, bandwidth: V) -> V {
        let beta = (V::PI * bandwidth / sample_rate).tan();
        let w0 = (V::PI + V::PI) * center / sample_rate;
        (beta + beta) / w0.sin()
    }

    #[inline(always)]
    fn build_notch_bw(sample_rate: V, center: V, bandwidth: V) -> Self {
        let k = Self::bandwidth_k(sample_rate, center, bandwidth);
        Self::build_general(Self::prewarp(sample_rate, center), k, V::ONE, -k, V::ZERO)
    }

    #[inline(always)]
    fn build_bandpass_bw(sample_rate: V, center: V, bandwidth: V) -> Self {
        let k = Self::bandwidth_k(sample_rate, center, bandwidth);
        Self::build_general(Self::prewarp(sample_rate, center), k, V::ZERO, k, V::ZERO)
    }

    #[inline(always)]
    fn build_peak(sample_rate: V, center: V, q: V) -> Self {
        let k = V::ONE / q;
        Self::build_general(Self::prewarp(sample_rate, center), k, V::ONE, -k, -V::TWO)
    }

    #[inline(always)]
    fn build_allpass(sample_rate: V, center: V, q: V) -> Self {
        let k = V::ONE / q;
        Self::build_general(Self::prewarp(sample_rate, center), k, V::ONE, -(k + k), V::ZERO)
    }

    #[inline(always)]
    fn build_bell(sample_rate: V, center: V, q: V, gain: V) -> Self {
        let a = gain.sqrt();
        let k = V::ONE / (q * a);
        Self::build_general(
            Self::prewarp(sample_rate, center),
            k,
            V::ONE,
            k * (a * a - V::ONE),
            V::ZERO,
        )
    }

    #[inline(always)]
    fn build_lowshelf(sample_rate: V, cutoff: V, q: V, gain: V) -> Self {
        let a = gain.sqrt();
        let g = Self::prewarp(sample_rate, cutoff) / a.sqrt();
        let k = V::ONE / q;
        Self::build_general(g, k, V::ONE, k * (a - V::ONE), a * a - V::ONE)
    }

    #[inline(always)]
    fn build_highshelf(sample_rate: V, cutoff: V, q: V, gain: V) -> Self {
        let a = gain.sqrt();
        let g = Self::prewarp(sample_rate, cutoff) * a.sqrt();
        let k = V::ONE / q;
        Self::build_general(g, k, a * a, k * (V::ONE - a) * a, V::ONE - a * a)
    }
}

/// Andrew Simper's state-variable filter ("Linear Trapezoidal Integrated SVF",
/// <https://cytomic.com/files/dsp/SvfLinearTrapOptimised2.pdf>).
///
/// Cutoff and resonance can change every sample without blowing up, so `coefs` may be
/// replaced between blocks (or between samples) without resetting the state. Runs in `V`
/// with coefficients stored as `S` (scalar or per lane).
#[derive(Debug, Clone, Copy)]
pub struct Svf<V, S = V> {
    /// Coefficients, replaceable between samples.
    pub coefs: SvfCoefs<S>,
    ic1eq: V,
    ic2eq: V,
}

#[thermite::no_panic_all]
impl<V: FloatVector, S> Svf<V, S> {
    /// A filter at rest.
    #[inline(always)]
    pub fn new(coefs: SvfCoefs<S>) -> Self {
        Self {
            coefs,
            ic1eq: V::ZERO,
            ic2eq: V::ZERO,
        }
    }

    /// A filter with state `(ic1eq, ic2eq)`.
    #[inline(always)]
    pub(crate) fn with_state(coefs: SvfCoefs<S>, ic1eq: V, ic2eq: V) -> Self {
        Self { coefs, ic1eq, ic2eq }
    }

    /// Clears the state, keeping the coefficients.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.ic1eq = V::ZERO;
        self.ic2eq = V::ZERO;
    }
}

// Filters at rest from each `SvfCoefs` design, parameters as there (Hz, `q`, amplitude
// `gain`).
filter_designs! {
    Svf, SvfCoefs: TranscendentalMath;
    lowpass / lowpass_v (sample_rate: A, cutoff: B, q: C);
    highpass / highpass_v (sample_rate: A, cutoff: B, q: C);
    bandpass / bandpass_v (sample_rate: A, center: B, q: C);
    notch / notch_v (sample_rate: A, center: B, q: C);
    peak / peak_v (sample_rate: A, center: B, q: C);
    allpass / allpass_v (sample_rate: A, center: B, q: C);
    bell / bell_v (sample_rate: A, center: B, q: C, gain: D);
    lowshelf / lowshelf_v (sample_rate: A, cutoff: B, q: C, gain: D);
    highshelf / highshelf_v (sample_rate: A, cutoff: B, q: C, gain: D);
}

/// Two [`Svf`] stages in series: a fourth-order (24 dB per octave) response.
///
/// The `lowpass`, `highpass` and `bandpass` designs put the first stage at the
/// Butterworth `$Q_1 = 1 / (2 \cos(\pi / 8))$` and the second at the caller's `q`, so `q
/// = Q_2 = 1 / (2 cos(3 pi / 8))` (about 1.3066) is the fourth-order Butterworth
/// response and larger `q` adds a resonant peak at the cutoff.
#[derive(Debug, Clone, Copy)]
pub struct Svf4<V, S = V> {
    /// The two stages, input first.
    pub stages: [Svf<V, S>; 2],
}

#[thermite::no_panic_all]
impl<V: FloatVector, S> Svf4<V, S> {
    /// Two stages at rest.
    #[inline(always)]
    pub fn new(first: SvfCoefs<S>, second: SvfCoefs<S>) -> Self {
        Self {
            stages: [Svf::new(first), Svf::new(second)],
        }
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> Svf4<V> {
    /// The first stage's Butterworth `q`, `1 / (2 cos(pi / 8))`.
    #[inline(always)]
    pub fn q1() -> V {
        // cos(pi / 8) = sqrt(2 + sqrt(2)) / 2.
        V::ONE / (V::TWO + V::SQRT_2).sqrt()
    }

    /// The second stage's Butterworth `q`, `1 / (2 cos(3 pi / 8))`.
    #[inline(always)]
    pub fn q2() -> V {
        // cos(3 pi / 8) = sqrt(2 - sqrt(2)) / 2.
        V::ONE / (V::TWO - V::SQRT_2).sqrt()
    }
}

/// The two stages' coefficients of each design, in `V`.
#[thermite::no_panic_all]
impl<V: TranscendentalMath> Svf4<V> {
    #[inline(always)]
    fn build_lowpass(sample_rate: V, cutoff: V, q: V) -> [SvfCoefs<V>; 2] {
        [
            SvfCoefs::build_lowpass(sample_rate, cutoff, Self::q1()),
            SvfCoefs::build_lowpass(sample_rate, cutoff, q),
        ]
    }

    #[inline(always)]
    fn build_highpass(sample_rate: V, cutoff: V, q: V) -> [SvfCoefs<V>; 2] {
        [
            SvfCoefs::build_highpass(sample_rate, cutoff, Self::q1()),
            SvfCoefs::build_highpass(sample_rate, cutoff, q),
        ]
    }

    #[inline(always)]
    fn build_bandpass(sample_rate: V, center: V, q: V) -> [SvfCoefs<V>; 2] {
        let mut first = SvfCoefs::build_bandpass(sample_rate, center, Self::q1());
        let mut second = SvfCoefs::build_bandpass(sample_rate, center, q);
        first.m1 = first.k;
        second.m1 = second.k;
        [first, second]
    }
}

/// Scalar (`$name::<S>`, computed in ISA `S`'s 1-lane register) and `_v` twins of the
/// [`Svf4`] designs.
macro_rules! svf4_designs {
    ($( $(#[$meta:meta])* $name:ident / $name_v:ident => $build:ident($($arg:ident: $ty:ident),*); )*) => {
        #[thermite::no_panic_all]
        impl<V: FloatVector, F: thermite::register::well_formed::WellFormedFloatElement> Svf4<V, F> {
            $(
                $(#[$meta])*
                ///
                #[doc = concat!("Scalar coefficients, computed in the 1-lane register of ISA `S`; [`", stringify!($name_v), "`](Svf4::", stringify!($name_v), ") takes per-lane or composite values.")]
                #[inline(always)]
                pub fn $name<S: FloatSimd<F>>($($arg: F),*) -> Self
                where
                    super::Fx1<S, F>: TranscendentalMath + GenericVector<Element = F>,
                {
                    let [a, b] = Svf4::<super::Fx1<S, F>>::$build($(<super::Fx1<S, F>>::splat($arg)),*);
                    Self::new(a.lane0(), b.lane0())
                }
            )*
        }

        #[thermite::no_panic_all]
        impl<V: TranscendentalMath> Svf4<V> {
            $(
                #[doc = concat!("As [`", stringify!($name), "`](Svf4::", stringify!($name), "), from values that convert into `V`: per-lane parameters, or composite ones whose derivatives carry through the design.")]
                #[inline(always)]
                pub fn $name_v<$($ty: IntoVector<V>),*>($($arg: $ty),*) -> Self {
                    let [a, b] = Self::$build($($arg.into_vector()),*);
                    Self::new(a, b)
                }
            )*
        }
    };
}

svf4_designs! {
    /// Fourth-order lowpass at `cutoff` Hz, second-stage resonance `q`.
    lowpass / lowpass_v => build_lowpass(sample_rate: A, cutoff: B, q: C);
    /// Fourth-order highpass at `cutoff` Hz, second-stage resonance `q`.
    highpass / highpass_v => build_highpass(sample_rate: A, cutoff: B, q: C);
    /// Two unit-peak bandpasses at `center` Hz, the second of quality `q`: gain 1 at the
    /// center, 12 dB per octave on each side.
    bandpass / bandpass_v => build_bandpass(sample_rate: A, center: B, q: C);
}

/// The second stage settles at the first stage's steady output.
#[thermite::no_panic_all]
impl<V: FloatVector, S: IntoVector<V>> Settle<V> for Svf4<V, S> {
    #[inline(always)]
    fn settle(&mut self, x: V) -> V {
        let y = self.stages[0].settle(x);
        self.stages[1].settle(y)
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector, S: IntoVector<V>> Node<V> for Svf4<V, S> {
    const LATENCY: usize = 34;
    const FMA_OPS: usize = 14;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        let y = self.stages[0].tick_p::<P>(x);
        self.stages[1].tick_p::<P>(y)
    }

    #[inline(always)]
    fn reset(&mut self) {
        self.stages[0].reset();
        self.stages[1].reset();
    }
}

/// State `(ic1eq, ic2eq)`. With `$v_3 = u - s_2$`, the recursion is linear:
///
/// ```math
/// A - I = \begin{pmatrix} 2 (a_1 - 1) & -2 a_2 \\ 2 a_2 & -2 a_3 \end{pmatrix}, \quad
/// B = \begin{pmatrix} 2 a_2 \\ 2 a_3 \end{pmatrix}, \quad
/// C = \begin{pmatrix} m_1 a_1 + m_2 a_2 & m_2 (1 - a_3) - m_1 a_2 \end{pmatrix}, \quad
/// D = m_0 + m_1 a_2 + m_2 a_3.
/// ```
#[thermite::no_panic_all]
impl<V: FloatVector, S: IntoVector<V>> LinearSystem<V> for Svf<V, S> {
    type Order = U2;
    type Outputs = U1;

    #[inline(always)]
    fn system(&self, lane: usize) -> StateSpace<V::Element, U2> {
        let c: SvfCoefs<V> = self.coefs.into_vector();
        let [a1, a2, a3] = [c.a1.extractv(lane), c.a2.extractv(lane), c.a3.extractv(lane)];
        let [m0, m1, m2] = [c.m0.extractv(lane), c.m1.extractv(lane), c.m2.extractv(lane)];
        let one = V::Element::ONE;
        let mut s = StateSpace::default();
        // Exact (Sterbenz) once a1 >= 1/2, which covers the low cutoffs where it matters.
        let a1m = a1 - one;
        s.a_delta[0][0] = a1m + a1m;
        s.a_delta[0][1] = -(a2 + a2);
        s.a_delta[1][0] = a2 + a2;
        s.a_delta[1][1] = -(a3 + a3);
        s.b[0][0] = a2 + a2;
        s.b[1][0] = a3 + a3;
        s.c[0][0] = m1.mul_add(a1, m2 * a2);
        s.c[0][1] = m2.mul_add(one - a3, -(m1 * a2));
        s.d[0][0] = m0 + m1.mul_add(a2, m2 * a3);
        s
    }

    #[inline(always)]
    fn state(&self, lane: usize) -> GenericArray<V::Element, U2> {
        let mut x = GenericArray::default();
        x[0] = self.ic1eq.extractv(lane);
        x[1] = self.ic2eq.extractv(lane);
        x
    }

    #[inline(always)]
    fn set_state(&mut self, lane: usize, x: GenericArray<V::Element, U2>) {
        self.ic1eq = self.ic1eq.insertv(lane, x[0]);
        self.ic2eq = self.ic2eq.insertv(lane, x[1]);
    }
}

/// At a constant input the band output and `ic1eq` are 0 and the low output and
/// `ic2eq` equal the input (exactly: `v3 = 0`), so the output is `(m0 + m2) x`.
#[thermite::no_panic_all]
impl<V: FloatVector, S: IntoVector<V>> Settle<V> for Svf<V, S> {
    #[inline(always)]
    fn settle(&mut self, x: V) -> V {
        let c: SvfCoefs<V> = self.coefs.into_vector();
        self.ic1eq = V::ZERO;
        self.ic2eq = x;
        (c.m0 + c.m2) * x
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector, S: IntoVector<V>> Node<V> for Svf<V, S> {
    // ic2eq -> v3 -> v2 -> ic2eq is sub, FMA, FMA, add, sub (measured 17 at tile 1).
    const LATENCY: usize = 17;
    const FMA_OPS: usize = 7;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        let c: SvfCoefs<V> = self.coefs.into_vector();
        let v3 = x - self.ic2eq;
        let v1 = c.a1.mul_adde(self.ic1eq, c.a2 * v3);
        let v2 = c.a2.mul_adde(self.ic1eq, c.a3.mul_adde(v3, self.ic2eq));
        [self.ic1eq, self.ic2eq] = flush_n::<V, P, 2>([v1 + v1 - self.ic1eq, v2 + v2 - self.ic2eq]);
        c.m0.mul_adde(x, c.m1.mul_adde(v1, c.m2 * v2))
    }

    #[inline(always)]
    fn reset(&mut self) {
        Svf::reset(self);
    }
}
