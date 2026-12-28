//! Step sequencer with per-step probability and swing.

use thermite::math::policy::Policy;
use thermite::prelude::*;
use thermite_rng::distr::RandomVector;

use thermite_dsp::math::count;
use thermite_dsp::node::Node;
use thermite_dsp::noise::White;
use thermite_dsp::random::{Rng, SeedLanes, WordRng};

/// Step sequencer per lane: `N` step values, played from `start` to `end` (exclusive,
/// looping) at `rate` steps per second, each step firing with its own probability.
///
/// Every lane has its own pattern (`steps[i]` holds step `i` of every lane), position
/// and random stream, so lanes running at different rates read different steps. The
/// read is a select over the `N` steps, so keep `N` small (16 or 32). Swing `s` (0...1)
/// lengthens even steps to `1 + s` and shortens odd ones to `1 - s` (step pairs keep
/// their total length). A step that does not fire leaves the output on the previous
/// value and the gate low, which [`gate`](Self::gate) reads it. The output glides toward each
/// new value with a one-pole of coefficient `glide` per sample (0 = jump).
#[derive(Debug, Clone, Copy)]
pub struct StepSeq<V, const N: usize, G = Rng<V>> {
    /// Step values.
    pub steps: [V; N],
    /// Firing probability per step (0...1).
    pub probability: [V; N],
    /// First step of the loop.
    pub start: usize,
    /// One past the last step of the loop (`start < end <= N`).
    pub end: usize,
    /// Swing amount `s` (0...1).
    pub swing: V,
    /// One-pole glide coefficient per sample (0 = jump).
    pub glide: V,
    /// Whole step pairs into the pattern, apart from the position within the pair
    /// (`0..2`), so the small per-sample step is not rounded against a large position.
    pair: V,
    within: V,
    step: V,
    index: V,
    count_prev: V,
    target: V,
    out: V,
    gate: V,
    rng: White<V, G>,
}

#[thermite::no_panic_all]
impl<V: RandomVector, const N: usize, G: WordRng<V::Bits>> StepSeq<V, N, G> {
    /// A sequencer at `rate` steps per second over all `N` steps, every step certain.
    #[inline(always)]
    pub fn new(sample_rate: V, rate: V, steps: [V; N], rng: G) -> Self {
        Self {
            steps,
            probability: [V::ONE; N],
            start: 0,
            end: N,
            swing: V::ZERO,
            glide: V::ZERO,
            pair: V::ZERO,
            within: V::ZERO,
            step: rate / sample_rate,
            index: -V::ONE,
            count_prev: -V::ONE,
            target: V::ZERO,
            out: V::ZERO,
            gate: V::ZERO,
            rng: White::new(rng),
        }
    }

    /// Lane `i`'s random stream seeded from `seed + i`.
    #[inline(always)]
    pub fn seeded(sample_rate: V, rate: V, steps: [V; N], seed: u64) -> Self
    where
        G: SeedLanes,
    {
        Self::new(sample_rate, rate, steps, G::seeded(seed, V::LANES))
    }

    /// Changes the rate, keeping the position.
    #[inline(always)]
    pub fn set_rate(&mut self, sample_rate: V, rate: V) {
        self.step = rate / sample_rate;
    }

    /// 1 on lanes whose current step fired, 0 otherwise.
    #[inline(always)]
    pub fn gate(&self) -> V {
        self.gate
    }

    /// The step index each lane is on (as a float), -1 before the first step.
    #[inline(always)]
    pub fn index(&self) -> V {
        self.index
    }

    /// `values[i]` where `index == i`, per lane.
    #[inline(always)]
    fn pick(values: &[V; N], index: V) -> V {
        let mut out = V::ZERO;
        let mut i = 0;
        while i < N {
            out = index.cmp_eq(count::<V>(i)).select(values[i], out);
            i += 1;
        }
        out
    }
}

#[thermite::no_panic_all]
impl<V: RandomVector, const N: usize, G: WordRng<V::Bits>> Node<V> for StepSeq<V, N, G> {
    const LATENCY: usize = 12;
    const FMA_OPS: usize = 2 * N + 12;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, _: V) -> V {
        let steps = self.end - self.start;
        let len = count::<V>(steps);
        // Position within a pair of steps decides the step under swing.
        let second = self.within.cmp_ge(V::ONE + self.swing);
        let n = self.pair.mul_adde(V::TWO, second.select(V::ONE, V::ZERO));
        let local = n - (n / len).floor() * len;
        let index = local + count::<V>(self.start);

        // A new step starts whenever the step count moves (also on one-step loops).
        let entered = n.cmp_ne(self.count_prev);
        self.count_prev = n;
        let draw = self.rng.tick_p::<P>(V::ZERO).mul_adde(V::HALF, V::HALF);
        let fires = entered & draw.cmp_lt(Self::pick(&self.probability, index));
        self.target = fires.select(Self::pick(&self.steps, index), self.target);
        self.gate = entered.select(fires.select(V::ONE, V::ZERO), self.gate);
        self.index = index;
        self.out = self.glide.mul_adde(self.out - self.target, self.target);

        let next = self.within + self.step;
        let carry = (next * V::HALF).floor();
        self.within = next - carry * V::TWO;
        // The pattern repeats after `steps / 2` pairs, or `steps` pairs for an odd count.
        let span = count::<V>(if steps % 2 == 0 { steps / 2 } else { steps });
        let pair = self.pair + carry;
        self.pair = pair - (pair / span).floor() * span;
        self.out
    }

    /// Back to before the first step, the random stream restarted.
    #[inline(always)]
    fn reset(&mut self) {
        (self.pair, self.within) = (V::ZERO, V::ZERO);
        (self.index, self.count_prev) = (-V::ONE, -V::ONE);
        (self.target, self.out, self.gate) = (V::ZERO, V::ZERO, V::ZERO);
        self.rng.reset();
    }
}
