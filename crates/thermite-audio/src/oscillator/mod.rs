//! Oscillators.
//!
//! Each takes its frequency in Hz as the node input, one per lane per sample, so a
//! chirp is just a changing input. The phase is in cycles (0...1) and the output uses
//! the phase from before the sample's increment ([`Dsf`] and [`WaveSynth`] advance
//! first). The initial phase is an argument.
//!
//! - The PolyBLEP [`PolySaw`] and [`PolyPulse`].
//! - [`Dsf`]: Moorer's discrete summation formula, band-limited by construction.
//! - [`Rossler`] and [`Lorenz`]: chaotic attractors, the input scaling the step.
//! - [`WaveSynth`], [`PhaseSynth`] and [`PulseWave`]: band-limited [`Wavetable`]
//!   playback. `PhaseSynth` takes a phase as its input, not a frequency.
//!
//! - [`SyncSaw`]: a hard-synced sawtooth, both jumps PolyBLEP-corrected at their exact
//!   sub-sample times.
//! - [`FmOperator`]: a sine with a phase-modulation input and self-feedback, for FM.
//! - [`Unison`]: `U` detuned, stereo-spread copies of any oscillator per lane.
//!
//! The general oscillators ([`Sine`](thermite_dsp::oscillator::Sine), `Ramp`, `Chirp`,
//! `ExpChirp`, `Quadrature`) are in [`thermite_dsp::oscillator`].

use thermite::math::policy::Policy;
use thermite::prelude::*;

use thermite_dsp::node::Node;
use thermite_dsp::oscillator::Phase;

mod chaotic;
mod dsf;
mod fm;
mod sync;
mod unison;
mod wavetable;

pub use chaotic::{Lorenz, Rossler};
pub use dsf::Dsf;
pub use fm::FmOperator;
pub use sync::SyncSaw;
pub use unison::Unison;
pub use wavetable::*;

/// The PolyBLEP correction `polyblep(t, dt)` with `inv_dt = 1 / dt`, branchless:
/// `2z - z^2 - 1` at `z = t / dt` for `t < dt`, `2z + z^2 + 1` at `z = (t - 1) / dt`
/// for `t > 1 - dt`, else 0.
#[inline(always)]
#[thermite::no_panic]
fn polyblep<V: FloatVector>(t: V, dt: V, inv_dt: V) -> V {
    let zl = t * inv_dt;
    let zh = (t - V::ONE) * inv_dt;
    let low = zl * (V::TWO - zl) - V::ONE;
    let high = zh * (V::TWO + zh) + V::ONE;
    t.cmp_lt(dt).select(low, t.cmp_gt(V::ONE - dt).select(high, V::ZERO))
}

/// PolyBLEP sawtooth: fast and fairly bandlimited.
#[derive(Debug, Clone, Copy)]
pub struct PolySaw<V>(Phase<V>);

#[thermite::no_panic_all]
impl<V: FloatVector> PolySaw<V> {
    /// A sawtooth at initial `phase` (in cycles).
    #[inline(always)]
    pub fn new(sample_rate: V, phase: V) -> Self {
        Self(Phase::new(sample_rate, phase))
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> Node<V> for PolySaw<V> {
    const LATENCY: usize = 9;
    const FMA_OPS: usize = 8;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, hz: V) -> V {
        let (phase, delta) = self.0.advance(hz);
        phase.mul_adde(V::TWO, -V::ONE) - polyblep(phase, delta, V::ONE / delta)
    }

    #[inline(always)]
    fn reset(&mut self) {
        self.0.reset();
    }
}

/// PolyBLEP pulse with per-lane duty cycle `width` (0...1). `width = 1/2` is a square
/// wave.
#[derive(Debug, Clone, Copy)]
pub struct PolyPulse<V> {
    phase: Phase<V>,
    /// Duty cycle per lane, 0...1.
    pub width: V,
}

#[thermite::no_panic_all]
impl<V: FloatVector> PolyPulse<V> {
    /// A pulse at initial `phase` (in cycles) with duty cycle `width`.
    #[inline(always)]
    pub fn new(sample_rate: V, phase: V, width: V) -> Self {
        Self {
            phase: Phase::new(sample_rate, phase),
            width,
        }
    }

    /// A square wave: [`PolyPulse`] at width 1/2.
    #[inline(always)]
    pub fn square(sample_rate: V, phase: V) -> Self {
        Self::new(sample_rate, phase, V::HALF)
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> Node<V> for PolyPulse<V> {
    const LATENCY: usize = 9;
    const FMA_OPS: usize = 14;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, hz: V) -> V {
        let (phase, delta) = self.phase.advance(hz);
        let inv = V::ONE / delta;
        let square = phase.cmp_lt(self.width).select(V::ONE, -V::ONE);
        let half = phase - self.width;
        square + polyblep(phase, delta, inv) - polyblep(half - half.floor(), delta, inv)
    }

    #[inline(always)]
    fn reset(&mut self) {
        self.phase.reset();
    }
}
