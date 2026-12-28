//! Slow random drift for analog-style pitch and parameter wander.

use thermite::math::TranscendentalMath;
use thermite::math::policy::Policy;
use thermite_rng::distr::RandomVector;

use thermite_dsp::noise::White;
use thermite_dsp::math::flush;
use thermite_dsp::node::Node;
use thermite_dsp::random::{Rng, SeedLanes, WordRng};

/// Unit-variance low-frequency noise per lane: white noise through a one-pole lowpass at
/// `rate` Hz, `$y_n = a y_{n-1} + (1 - a) x_n$` with `$a = e^{-2 \pi \cdot \text{rate} /
/// f_s}$`, scaled so its variance is 1.
///
/// For uniform `x` in -1...1 (variance 1/3) the one-pole's output variance is `$\frac{1}{3}
/// \frac{1 - a}{1 + a}$`, so the scale is `$\sqrt{3 (1 + a) / (1 - a)}$`. Multiply by an
/// amount in cents for oscillator drift (`2^(cents drift / 1200)` per voice), or by any
/// parameter range. Lanes are independent streams.
#[derive(Debug, Clone, Copy)]
pub struct Drift<V, G = Rng<V>> {
    noise: White<V, G>,
    a: V,
    one_minus_a: V,
    scale: V,
    y: V,
}

#[thermite::no_panic_all]
impl<V: RandomVector + TranscendentalMath, G: WordRng<V::Bits>> Drift<V, G> {
    /// Drift with bandwidth `rate` Hz (`> 0`), drawn from `rng`.
    #[inline(always)]
    pub fn new(sample_rate: V, rate: V, rng: G) -> Self {
        let a = (-(V::TAU * rate / sample_rate)).exp();
        let one_minus_a = V::ONE - a;
        let three: V = thermite::const_splat!(int <V::Element>: 3);
        Self {
            noise: White::new(rng),
            a,
            one_minus_a,
            scale: (three * (V::ONE + a) / one_minus_a).sqrt(),
            y: V::ZERO,
        }
    }

    /// Lane `i` seeded from `seed + i`.
    #[inline(always)]
    pub fn seeded(sample_rate: V, rate: V, seed: u64) -> Self
    where
        G: SeedLanes,
    {
        Self::new(sample_rate, rate, G::seeded(seed, V::LANES))
    }
}

#[thermite::no_panic_all]
impl<V: RandomVector, G: WordRng<V::Bits>> Node<V> for Drift<V, G> {
    const LATENCY: usize = 4;
    const FMA_OPS: usize = 3;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, _: V) -> V {
        let x = self.noise.tick_p::<P>(V::ZERO);
        self.y = flush::<V, P>(self.a.mul_adde(self.y, self.one_minus_a * x));
        self.y * self.scale
    }

    /// Restarts the random streams and the filter at 0.
    #[inline(always)]
    fn reset(&mut self) {
        self.noise.reset();
        self.y = V::ZERO;
    }
}
