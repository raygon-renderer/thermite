//! Oscillators.
//!
//! Each takes its frequency in Hz as the node input, one per lane per sample, so a
//! chirp is just a changing input. The phase is in cycles (0...1) and the output uses
//! the phase from before the sample's increment, as in fundsp. fundsp starts each
//! oscillator at a pseudorandom phase from its graph position, while here the initial
//! phase is an argument.
//!
//! - [`Sine`] and [`Ramp`].
//! - [`Phase`]: the phase accumulator behind them, for building other oscillators.
//!
//! [`Chirp`] and [`ExpChirp`] are sources instead: sweeps whose phase follows a closed
//! form exactly, for measurement signals. So is [`Quadrature`], a recursive sine/cosine
//! pair at a fixed frequency.

use thermite::math::TranscendentalMathWithPolicy;
use thermite::math::policy::Policy;
use thermite::prelude::*;

use crate::node::Node;

mod quadrature;

pub use quadrature::Quadrature;

/// Per-lane phase accumulator in cycles (0...1), the core of [`Sine`] and [`Ramp`].
///
/// Each [`advance`](Self::advance) adds `hz / sample_rate` and wraps to one cycle,
/// returning the phase from before the step, so an oscillator built on it outputs
/// its starting phase on the first sample.
#[derive(Debug, Clone, Copy)]
pub struct Phase<V> {
    phase: V,
    sample_duration: V,
    phase0: V,
}

#[thermite::no_panic_all]
impl<V: FloatVector> Phase<V> {
    /// An accumulator at initial `phase` (in cycles), which [`reset`](Self::reset)
    /// returns to.
    #[inline(always)]
    pub fn new(sample_rate: V, phase: V) -> Self {
        Self {
            phase,
            sample_duration: V::ONE / sample_rate,
            phase0: phase,
        }
    }

    /// Back to the initial phase.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.phase = self.phase0;
    }

    /// Advances by `hz` and returns the phase before the advance and the increment
    /// (`hz / sample_rate`).
    #[inline(always)]
    pub fn advance(&mut self, hz: V) -> (V, V) {
        let phase = self.phase;
        let delta = hz * self.sample_duration;
        let next = phase + delta;
        self.phase = next - next.floor();
        (phase, delta)
    }
}

/// Sine oscillator: `sin(2 pi phase)`.
#[derive(Debug, Clone, Copy)]
pub struct Sine<V>(Phase<V>);

#[thermite::no_panic_all]
impl<V: FloatVector> Sine<V> {
    /// A sine at initial `phase` (in cycles).
    #[inline(always)]
    pub fn new(sample_rate: V, phase: V) -> Self {
        Self(Phase::new(sample_rate, phase))
    }
}

#[thermite::no_panic_all]
impl<V: TranscendentalMathWithPolicy> Node<V> for Sine<V> {
    // phase -> add, floor, sub.
    const LATENCY: usize = 9;
    const FMA_OPS: usize = 12;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, hz: V) -> V {
        let (phase, _) = self.0.advance(hz);
        // sin(2 pi phase) as sin_pi(2 phase): the doubling is exact.
        (phase + phase).sin_pi_p::<P>()
    }

    #[inline(always)]
    fn reset(&mut self) {
        self.0.reset();
    }
}

/// Ramp (sawtooth from 0 to 1) that outputs its phase.
#[derive(Debug, Clone, Copy)]
pub struct Ramp<V>(Phase<V>);

#[thermite::no_panic_all]
impl<V: FloatVector> Ramp<V> {
    /// A ramp at initial `phase` (in cycles).
    #[inline(always)]
    pub fn new(sample_rate: V, phase: V) -> Self {
        Self(Phase::new(sample_rate, phase))
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> Node<V> for Ramp<V> {
    const LATENCY: usize = 9;
    const FMA_OPS: usize = 1;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, hz: V) -> V {
        self.0.advance(hz).0
    }

    #[inline(always)]
    fn reset(&mut self) {
        self.0.reset();
    }
}

/// Sine with a linear frequency sweep, `f(t) = f0 + rate t` Hz: `sin(2 pi phi(t))` with
/// phase `$\phi(t) = \phi_0 + f_0 t + \text{rate}\, t^2 / 2$` cycles. A source: the
/// input is ignored.
///
/// Sample `n` advances the phase by `phi((n + 1) / fs) - phi(n / fs) = d0 + n dd` (`d0 =
/// f0 / fs + rate / (2 fs^2)`, `dd = rate / fs^2`), computed from a sample counter so
/// the increment never accumulates error. The phase wraps to one cycle, so it keeps
/// full precision over any length. The counter is exact to `2^24` samples in `f32`
/// (about 5.8 minutes at 48 kHz).
#[derive(Debug, Clone, Copy)]
pub struct Chirp<V> {
    phase: V,
    d0: V,
    dd: V,
    n: V,
    phase0: V,
}

#[thermite::no_panic_all]
impl<V: FloatVector> Chirp<V> {
    /// A sweep from `f0` Hz changing by `rate` Hz per second, starting at `phase`
    /// cycles.
    #[inline(always)]
    pub fn new(sample_rate: V, f0: V, rate: V, phase: V) -> Self {
        let dt = V::ONE / sample_rate;
        let dd = rate * dt * dt;
        let phase = phase - phase.floor();
        Self {
            phase,
            d0: f0.mul_adde(dt, dd * V::HALF),
            dd,
            n: V::ZERO,
            phase0: phase,
        }
    }

    /// A sweep from `f0` to `f1` Hz over `duration` seconds (continuing past it).
    #[inline(always)]
    pub fn sweep(sample_rate: V, f0: V, f1: V, duration: V, phase: V) -> Self {
        Self::new(sample_rate, f0, (f1 - f0) / duration, phase)
    }
}

#[thermite::no_panic_all]
impl<V: TranscendentalMathWithPolicy> Node<V> for Chirp<V> {
    // Like Sine: phase add, floor, sub.
    const LATENCY: usize = 9;
    const FMA_OPS: usize = 13;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, _: V) -> V {
        let phase = self.phase;
        let next = phase + self.n.mul_adde(self.dd, self.d0);
        self.phase = next - next.floor();
        self.n += V::ONE;
        (phase + phase).sin_pi_p::<P>()
    }

    #[inline(always)]
    fn reset(&mut self) {
        self.phase = self.phase0;
        self.n = V::ZERO;
    }
}

/// Sine with an exponential (logarithmic) frequency sweep, A. Farina's swept sine
/// ("Simultaneous measurement of impulse response and distortion with a swept-sine
/// technique", AES 108th convention, 2000): `$f(t) = f_0 (f_1 / f_0)^{t / T}$`, phase
/// `$\phi(t) = \phi_0 + f_0 T (e^{L t / T} - 1) / L$` cycles with `$L = \ln(f_1 / f_0)$`.
/// A source: the input is ignored.
///
/// Sample `n` advances the phase by `phi((n + 1) / fs) - phi(n / fs) = d0 e^(a n)` with
/// `a = L / (fs T)` and `d0 = (f0 / fs) (e^a - 1) / a`. The exponential is evaluated
/// each sample (under the tick's policy) rather than multiplied up, so its error does
/// not accumulate.
#[derive(Debug, Clone, Copy)]
pub struct ExpChirp<V> {
    phase: V,
    d0: V,
    a: V,
    n: V,
    phase0: V,
}

#[thermite::no_panic_all]
impl<V: TranscendentalMathWithPolicy> ExpChirp<V> {
    /// A sweep from `f0` to `f1` Hz (both positive) over `duration` seconds (continuing
    /// past it), starting at `phase` cycles.
    #[inline(always)]
    pub fn new(sample_rate: V, f0: V, f1: V, duration: V, phase: V) -> Self {
        let a = (f1 / f0).ln() / (sample_rate * duration);
        // (e^a - 1) / a -> 1 as a -> 0 (a constant tone).
        let ratio = a.cmp_eq(V::ZERO).select(V::ONE, a.exp_m1() / a);
        let phase = phase - phase.floor();
        Self {
            phase,
            d0: f0 / sample_rate * ratio,
            a,
            n: V::ZERO,
            phase0: phase,
        }
    }
}

#[thermite::no_panic_all]
impl<V: TranscendentalMathWithPolicy> Node<V> for ExpChirp<V> {
    const LATENCY: usize = 9;
    const FMA_OPS: usize = 24;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, _: V) -> V {
        let phase = self.phase;
        let next = phase + self.d0 * (self.a * self.n).exp_p::<P>();
        self.phase = next - next.floor();
        self.n += V::ONE;
        (phase + phase).sin_pi_p::<P>()
    }

    #[inline(always)]
    fn reset(&mut self) {
        self.phase = self.phase0;
        self.n = V::ZERO;
    }
}
