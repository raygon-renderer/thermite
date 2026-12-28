//! Low-frequency oscillator with skew and random shapes.

use thermite::math::TranscendentalMathWithPolicy;
use thermite::math::policy::Policy;
use thermite::prelude::*;
use thermite_rng::distr::RandomVector;

use thermite_dsp::node::Node;
use thermite_dsp::noise::White;
use thermite_dsp::random::{Rng, SeedLanes, WordRng};

/// Waveform of an [`Lfo`], all in -1...1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LfoWave {
    /// `sin(2 pi p)`.
    Sine,
    /// Triangle in phase with the sine (0 at `p = 0`, 1 at 1/4).
    Triangle,
    /// Rising ramp `2p - 1`.
    SawUp,
    /// Falling ramp `1 - 2p`.
    SawDown,
    /// 1 for `p < width`, -1 after.
    Square,
    /// A new uniform random value at the start of every cycle, held.
    SampleHold,
    /// Random values at the cycle starts joined by a raised-cosine glide.
    SmoothRandom,
}

/// Control-rate oscillator per lane, evaluated every sample: one phase accumulator, a
/// choice of [`LfoWave`] and a phase skew `a` (-1...1) that warps the phase as `$p + a
/// \sin(2 \pi p) / (2 \pi)$` (monotonic for `|a| < 1`, the ends fixed), so the
/// waveform's rise and fall take different shares of the cycle. Random shapes draw from
/// one stream per lane.
///
/// As a [`Node`] the input is ignored. [`sync`](Self::sync) restarts chosen lanes at a
/// phase (key sync, or a tempo clock's beat).
#[derive(Debug, Clone, Copy)]
pub struct Lfo<V, G = Rng<V>> {
    phase: V,
    step: V,
    /// The waveform, lane-uniform.
    pub wave: LfoWave,
    /// Phase skew `a`.
    pub skew: V,
    /// Duty cycle of [`LfoWave::Square`].
    pub width: V,
    rng: White<V, G>,
    held: V,
    prev: V,
    phase0: V,
}

#[thermite::no_panic_all]
impl<V: RandomVector + TranscendentalMathWithPolicy, G: WordRng<V::Bits>> Lfo<V, G> {
    /// An LFO at `rate` Hz from `phase` cycles, random shapes drawn from `rng`.
    #[inline(always)]
    pub fn new(sample_rate: V, rate: V, phase: V, wave: LfoWave, rng: G) -> Self {
        Self {
            phase,
            step: rate / sample_rate,
            wave,
            skew: V::ZERO,
            width: V::HALF,
            rng: White::new(rng),
            held: V::ZERO,
            prev: V::ZERO,
            phase0: phase,
        }
    }

    /// Lane `i`'s random stream seeded from `seed + i`.
    #[inline(always)]
    pub fn seeded(sample_rate: V, rate: V, phase: V, wave: LfoWave, seed: u64) -> Self
    where
        G: SeedLanes,
    {
        Self::new(sample_rate, rate, phase, wave, G::seeded(seed, V::LANES))
    }

    /// Changes the rate, keeping the phase.
    #[inline(always)]
    pub fn set_rate(&mut self, sample_rate: V, rate: V) {
        self.step = rate / sample_rate;
    }

    /// Restarts the lanes in `m` at `phase` cycles.
    #[inline(always)]
    pub fn sync(&mut self, m: V::Mask, phase: V) {
        self.phase = m.select(phase, self.phase);
    }
}

#[thermite::no_panic_all]
impl<V: RandomVector + TranscendentalMathWithPolicy, G: WordRng<V::Bits>> Node<V> for Lfo<V, G> {
    const LATENCY: usize = 9;
    const FMA_OPS: usize = 30;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, _: V) -> V {
        let p = self.phase;
        let next = p + self.step;
        let wrapped = next.cmp_ge(V::ONE);
        self.phase = next - next.floor();

        let draw = self.rng.tick_p::<P>(V::ZERO);
        let (prev, held) = (self.prev, self.held);
        let random = matches!(self.wave, LfoWave::SampleHold | LfoWave::SmoothRandom);
        if random {
            // The next cycle's values, first heard on the next sample, where it starts.
            self.prev = wrapped.select(held, prev);
            self.held = wrapped.select(draw, held);
        }

        let w = (self.skew * (p + p).sin_pi_p::<P>()).mul_adde(V::FRAC_1_PI * V::HALF, p);
        match self.wave {
            LfoWave::Sine => (w + w).sin_pi_p::<P>(),
            LfoWave::Triangle => {
                let q = w + thermite::const_splat!(ratio <V::Element>: 3 / 4);
                (q - q.floor() - V::HALF).abs().mul_adde(V::TWO + V::TWO, -V::ONE)
            }
            LfoWave::SawUp => w.mul_adde(V::TWO, -V::ONE),
            LfoWave::SawDown => w.nmul_adde(V::TWO, V::ONE),
            LfoWave::Square => w.cmp_lt(self.width).select(V::ONE, -V::ONE),
            LfoWave::SampleHold => held,
            LfoWave::SmoothRandom => {
                let t = (V::ONE - w.cos_pi_p::<P>()) * V::HALF;
                t.mix(prev, held)
            }
        }
    }

    /// Back to the initial phase, the random stream restarted.
    #[inline(always)]
    fn reset(&mut self) {
        self.phase = self.phase0;
        self.rng.reset();
        (self.held, self.prev) = (V::ZERO, V::ZERO);
    }
}
