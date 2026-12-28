//! Second-order phase-locked loop and the loop-filter gain design shared with the
//! timing loop.

use thermite::math::RealMathWithPolicy;
use thermite::math::policy::Policy;
use thermite::prelude::*;

use super::nco::Nco;
use crate::policy::DefaultDspPolicy;

/// Proportional and integral gains of a second-order loop (see [`loop_gains`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoopGains<E> {
    /// `$K_1$`, on the error.
    pub proportional: E,
    /// `$K_2$`, on the accumulated error.
    pub integral: E,
}

/// Gains of a discrete second-order loop with damping `zeta` and noise bandwidth
/// `bn_t` (one-sided, times the update interval `T`), detector gain `kd` and
/// controlled-oscillator gain `k0`, as in M. Rice, *Digital Communications: A
/// Discrete-Time Approach* (Pearson, 2009), Appendix C:
///
/// ```math
/// \theta = \frac{B_n T}{\zeta + 1/(4\zeta)}, \quad
/// d = 1 + 2\zeta\theta + \theta^2, \quad
/// K_1 = \frac{4\zeta\theta}{d\, K_d K_0}, \quad
/// K_2 = \frac{4\theta^2}{d\, K_d K_0}.
/// ```
///
/// The loop they assume: error `$e_n = K_d (\theta_n - \hat\theta_n)$`, filter
/// `$v_n = K_1 e_n + K_2 \sum_{k \le n} e_k$`, oscillator `$\hat\theta_{n+1} =
/// \hat\theta_n + K_0 v_n$`. Its characteristic polynomial is `$z^2 + (k_1 + k_2 - 2) z
/// + 1 - k_1$` (`$k_i = K_d K_0 K_i$`), and the gains above make it the bilinear
/// (Tustin) image of the analog loop `$s^2 + 2\zeta\omega_n s + \omega_n^2$` with
/// `$\theta = \omega_n T / 2$`. `$B_n = (\omega_n / 2)(\zeta + 1/(4\zeta))$` is the analog
/// prototype's noise bandwidth (Gardner, _Phaselock Techniques_, 3rd ed., 2005), close to
/// the discrete loop's for `$B_n T \ll 1$`.
#[thermite::no_panic]
pub fn loop_gains<E: FloatElement>(bn_t: E, zeta: E, kd: E, k0: E) -> LoopGains<E> {
    let four = E::from_int(4);
    let theta = bn_t / (zeta + E::ONE / (four * zeta));
    let d = E::ONE + (E::ONE + E::ONE) * zeta * theta + theta * theta;
    let scale = d * kd * k0;
    LoopGains {
        proportional: four * zeta * theta / scale,
        integral: four * theta * theta / scale,
    }
}

/// Second-order phase-locked loop on complex baseband: an [`Nco`] at a nominal
/// frequency, the exact phase detector `$e = \arg(x\, e^{-j 2\pi\hat\phi}) / 2\pi$` (cycles,
/// so `$K_d = 1$` while `$|e| < 1/2$`), and the proportional-plus-integral filter of
/// [`loop_gains`] with `$K_0 = 1$`:
///
/// ```math
/// I_n = I_{n-1} + K_2 e_n, \qquad \hat\phi_{n+1} = \hat\phi_n + f_0 + K_1 e_n + I_n .
/// ```
///
/// Type 2: it tracks a phase step and a frequency step (phase ramp) with zero
/// steady-state error, and the integrator holds the frequency offset. Other detectors (a
/// Costas loop for BPSK, decision-directed QAM) drive the same loop through
/// [`advance`](Self::advance).
pub struct Pll<V: FloatVectorWithBits> {
    nco: Nco<V>,
    k1: V,
    k2: V,
    integ: V,
}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits> Clone for Pll<V> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

impl<V: FloatVectorWithBits> Copy for Pll<V> {}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits> Pll<V> {
    /// A loop around an oscillator at `freq` cycles per sample and `phase` cycles, with
    /// gains `$K_1$` (`proportional`) and `$K_2$` (`integral`) per lane.
    #[inline(always)]
    pub fn new(freq: V, phase: V, proportional: V, integral: V) -> Self {
        Self {
            nco: Nco::new(freq, phase),
            k1: proportional,
            k2: integral,
            integ: V::ZERO,
        }
    }

    /// A loop with gains from [`loop_gains`] for noise bandwidth `bn_t` (per sample) and
    /// damping `zeta`, with the unit-gain phase detector of [`tick_p`](Self::tick_p).
    #[inline(always)]
    pub fn with_bandwidth(freq: V, phase: V, bn_t: V::Element, zeta: V::Element) -> Self {
        let one = <V::Element as thermite::element::Element>::ONE;
        let g = loop_gains(bn_t, zeta, one, one);
        Self::new(freq, phase, V::splat(g.proportional), V::splat(g.integral))
    }

    /// The oscillator.
    #[inline(always)]
    pub fn nco(&self) -> &Nco<V> {
        &self.nco
    }

    /// The tracked frequency in cycles per sample: nominal plus the integrator.
    #[inline(always)]
    pub fn frequency(&self) -> V {
        self.nco.frequency() + self.integ
    }

    /// One loop update from a phase error `e` (cycles, positive when the input leads):
    /// accumulates the integrator and advances the oscillator.
    #[inline(always)]
    pub fn advance(&mut self, e: V) {
        self.integ = self.k2.mul_adde(e, self.integ);
        let v = self.k1.mul_adde(e, self.integ);
        self.nco.step_by(v);
    }

    /// Clears the integrator and returns the oscillator to its initial phase.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.integ = V::ZERO;
        self.nco.reset();
    }
}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits + RealMathWithPolicy> Pll<V> {
    /// Derotates the sample `re + j im` by the oscillator, measures the phase error and
    /// updates the loop. Returns the derotated sample and the error in cycles.
    #[inline(always)]
    pub fn tick_p<P: Policy>(&mut self, re: V, im: V) -> (V, V, V) {
        let (c, s) = self.nco.cos_sin_p::<P>();
        let yr = re.mul_adde(c, im * s);
        let yi = im.mul_adde(c, -(re * s));
        let e = yi.atan2_p::<P>(yr) / (V::PI + V::PI);
        self.advance(e);
        (yr, yi, e)
    }

    /// [`tick_p`](Self::tick_p) under [`DefaultDspPolicy`].
    #[inline(always)]
    pub fn tick(&mut self, re: V, im: V) -> (V, V, V) {
        self.tick_p::<DefaultDspPolicy>(re, im)
    }
}
