//! Carrier phase detectors (Costas and decision directed) and a carrier-recovery loop
//! that drives a [`Pll`] with them.

use thermite::math::RealMathWithPolicy;
use thermite::math::policy::Policy;
use thermite::prelude::*;

use super::pll::Pll;
use super::ted::slice;
use crate::policy::DefaultDspPolicy;

/// A carrier phase detector: the phase error in cycles of a derotated sample `re + j im`,
/// positive when the sample leads its constellation point. Each detector here is scaled
/// to unit small-signal gain (`$dS/d\phi = 1$` at `$\phi = 0$`, `$S$` the S-curve: the
/// expected error at phase offset `$\phi$` cycles) for the amplitude it names, so the
/// gains of [`loop_gains`](super::loop_gains) with `kd = 1` apply.
pub trait PhaseDetector<V> {
    /// The phase error in cycles.
    fn error(&self, re: V, im: V) -> V;
}

/// The Costas loop detector for BPSK (J. P. Costas, "Synchronous communications", Proc.
/// IRE 44(12), 1956): `$e = I Q / (2\pi)$`. For a symbol of amplitude `a` at phase
/// `$\phi$`, `$S(\phi) = a^2 \sin(4\pi\phi) / (4\pi)$`: gain `$a^2$`, stable points every
/// half cycle (the BPSK phase ambiguity). No decisions, so it also works before timing
/// or amplitude settle, at the cost of a gain proportional to power.
#[derive(Debug, Clone, Copy, Default)]
pub struct CostasBpsk;

#[thermite::no_panic_all]
impl<V: FloatVector> PhaseDetector<V> for CostasBpsk {
    #[inline(always)]
    fn error(&self, re: V, im: V) -> V {
        let inv_2pi: V = V::splat(<V::Element as FloatConsts>::FRAC_1_PI) * V::HALF;
        re * im * inv_2pi
    }
}

/// The decision-directed BPSK detector: `$e = \mathrm{sgn}(I)\, Q / (2\pi)$`, `$S(\phi) =
/// |a| \operatorname{sgn}(\cos 2\pi\phi) \sin(2\pi\phi) / (2\pi)$`: gain `|a|`, linear in
/// `a` (the Costas loop with the in-phase arm hard limited).
#[derive(Debug, Clone, Copy, Default)]
pub struct DecisionBpsk;

#[thermite::no_panic_all]
impl<V: FloatVector> PhaseDetector<V> for DecisionBpsk {
    #[inline(always)]
    fn error(&self, re: V, im: V) -> V {
        let inv_2pi: V = V::splat(<V::Element as FloatConsts>::FRAC_1_PI) * V::HALF;
        slice(re) * im * inv_2pi
    }
}

/// The decision-directed QPSK detector (the QPSK Costas loop with hard-limited arms):
/// `$e = [\mathrm{sgn}(I)\, Q - \mathrm{sgn}(Q)\, I] / (4\pi)$`. For unit arms (`$\pm1 \pm
/// j$`) at phase `$|\phi| < 1/8$`, `$I = \cos\theta \mp \sin\theta$` and the bracket is
/// `$2\sin\theta$`, `$\theta = 2\pi\phi$`, so `$S(\phi) = \sin(2\pi\phi) / (2\pi)$`, period
/// a quarter cycle.
#[derive(Debug, Clone, Copy, Default)]
pub struct DecisionQpsk;

#[thermite::no_panic_all]
impl<V: FloatVector> PhaseDetector<V> for DecisionQpsk {
    #[inline(always)]
    fn error(&self, re: V, im: V) -> V {
        let inv_4pi: V = V::splat(<V::Element as FloatConsts>::FRAC_1_PI) * V::HALF * V::HALF;
        slice(re).mul_adde(im, -(slice(im) * re)) * inv_4pi
    }
}

/// The exact decision-directed phase for QPSK: the angle between the sample and its
/// decision (each arm sliced to `$\pm1$`), `$e = \arg(y\, \hat a^*) / (2\pi)$`. Inside the
/// decision region `$|\phi| < 1/8$`, `$S(\phi) = \phi$` exactly and independently of
/// amplitude, so a noiseless loop is exactly the linear loop of
/// [`loop_gains`](super::loop_gains).
#[derive(Debug, Clone, Copy, Default)]
pub struct DecisionAngleQpsk;

#[thermite::no_panic_all]
impl<V: RealMathWithPolicy> PhaseDetector<V> for DecisionAngleQpsk {
    #[inline(always)]
    fn error(&self, re: V, im: V) -> V {
        let (ar, ai) = (slice(re), slice(im));
        // y conj(a)
        let x = re.mul_adde(ar, im * ai);
        let y = im.mul_adde(ar, -(re * ai));
        angle_cycles(y, x)
    }
}

/// [`DecisionAngleQpsk`] for BPSK: decisions on the real axis, `$e = \arg(y\,
/// \mathrm{sgn}(I)) / (2\pi)$`, `$S(\phi) = \phi$` for `$|\phi| < 1/4$`.
#[derive(Debug, Clone, Copy, Default)]
pub struct DecisionAngleBpsk;

#[thermite::no_panic_all]
impl<V: RealMathWithPolicy> PhaseDetector<V> for DecisionAngleBpsk {
    #[inline(always)]
    fn error(&self, re: V, im: V) -> V {
        let a = slice(re);
        angle_cycles(im * a, re * a)
    }
}

/// `atan2(y, x) / 2 pi`. Subnormal pairs are first scaled up by their larger magnitude
/// (the angle is scale-free), since atan2 loses them to underflow.
#[inline(always)]
#[thermite::no_panic]
fn angle_cycles<V: RealMathWithPolicy>(y: V, x: V) -> V {
    let m = y.abs().max(x.abs());
    let m = m.cmp_lt(V::MIN_POSITIVE).select(m.cmp_gt(V::ZERO).select(m, V::ONE), V::ONE);
    (y / m).atan2_p::<DefaultDspPolicy>(x / m) / (V::PI + V::PI)
}

/// Carrier recovery: derotates each sample by a [`Pll`]'s oscillator, measures the phase
/// error with a [`PhaseDetector`] and advances the loop (proportional plus integral, type
/// 2: phase and frequency offsets are tracked with no steady-state error). Lanes are
/// independent channels.
#[derive(Clone, Copy)]
pub struct CarrierLoop<V: FloatVectorWithBits, D> {
    pll: Pll<V>,
    detector: D,
}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits + RealMathWithPolicy, D: PhaseDetector<V>> CarrierLoop<V, D> {
    /// A loop around an oscillator at `freq` cycles per sample and `phase` cycles with
    /// gains `$K_1$`, `$K_2$`.
    #[inline(always)]
    pub fn new(detector: D, freq: V, phase: V, proportional: V, integral: V) -> Self {
        Self {
            pll: Pll::new(freq, phase, proportional, integral),
            detector,
        }
    }

    /// Gains from [`loop_gains`](super::loop_gains) for noise bandwidth `bn_t` (per
    /// sample, or per symbol at one sample per symbol) and damping `zeta`, for the unit
    /// detector gain of this module's detectors.
    #[inline(always)]
    pub fn with_bandwidth(detector: D, freq: V, phase: V, bn_t: V::Element, zeta: V::Element) -> Self {
        Self {
            pll: Pll::with_bandwidth(freq, phase, bn_t, zeta),
            detector,
        }
    }

    /// The loop's oscillator and filter.
    #[inline(always)]
    pub fn pll(&self) -> &Pll<V> {
        &self.pll
    }

    /// The tracked frequency in cycles per sample.
    #[inline(always)]
    pub fn frequency(&self) -> V {
        self.pll.frequency()
    }

    /// Derotates `re + j im`, measures and updates. Returns the derotated sample and the
    /// phase error in cycles.
    #[inline(always)]
    #[may_panic]
    pub fn tick_p<P: Policy>(&mut self, re: V, im: V) -> (V, V, V) {
        let (c, s) = self.pll.nco().cos_sin_p::<P>();
        let yr = re.mul_adde(c, im * s);
        let yi = im.mul_adde(c, -(re * s));
        let e = self.detector.error(yr, yi);
        self.pll.advance(e);
        (yr, yi, e)
    }

    /// [`tick_p`](Self::tick_p) under [`DefaultDspPolicy`].
    #[inline(always)]
    #[may_panic]
    pub fn tick(&mut self, re: V, im: V) -> (V, V, V) {
        self.tick_p::<DefaultDspPolicy>(re, im)
    }

    /// Clears the integrator and returns the oscillator to its initial phase.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.pll.reset();
    }
}
