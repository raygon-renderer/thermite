//! Random event schedulers: Poisson processes per lane, for granular synthesis and
//! other stochastic triggering.
//!
//! - [`Poisson`]: a homogeneous Poisson process per lane, exponential gaps at a rate per
//!   lane.
//! - [`Thinned`]: a Poisson process whose rate varies per sample (the node input), by
//!   Lewis and Shedler's thinning ("Simulation of nonhomogeneous Poisson processes by
//!   thinning", Naval Research Logistics Quarterly 26(3), 1979): candidates at a fixed
//!   `rate_max`, each kept with probability `rate(t) / rate_max`.
//!
//! Event times are continuous: sample `n` covers times `n...n + 1` (in samples). Each
//! tick returns the number of events in its sample per lane (almost always 0 or 1 at
//! audio rates), which chains straight into a triggered envelope (thermite-audio's
//! `CosineShot`, for one). [`step_p`](Poisson::step_p) also gives
//! the first event's offset within the sample, for sub-sample placement.

use thermite::math::TranscendentalMathWithPolicy;
use thermite::math::policy::{DefaultPolicy, Policy};
use thermite::prelude::*;
use thermite_rng::distr::{self, RandomVector};

use crate::node::Node;
use crate::random::{Rng, SeedLanes, WordRng};

/// One sample's events per lane.
#[derive(Debug, Clone, Copy)]
pub struct Events<V> {
    /// Events in the sample.
    pub count: V,
    /// The first event's time within the sample (0...1 samples), or 1 if none.
    pub first: V,
}

/// Samples per event at `rate` Hz, infinite (never) for a rate that is not positive. At least
/// `1 / 1024`: a tick draws gaps until they pass its sample, which gaps of zero never do.
#[inline(always)]
#[thermite::no_panic]
fn spacing<V: FloatVector>(sample_rate: V, rate: V) -> V {
    let least = thermite::const_splat!(ratio <V::Element>: 1 / 1024);
    rate.cmp_gt(V::ZERO).select((sample_rate / rate).max(least), V::INFINITY)
}

/// Exponential gaps with mean `mean` samples.
#[inline(always)]
#[thermite::no_panic]
fn gap<V: RandomVector + TranscendentalMathWithPolicy, G: WordRng<V::Bits>, P: Policy>(rng: &mut G, mean: V) -> V {
    distr::exponential_p::<V, P>(rng.next_word()) * mean
}

/// A homogeneous Poisson process per lane: events at `rate` Hz with independent
/// exponential gaps, so the count in `T` seconds is Poisson with mean and variance
/// `rate T`. [`PoissonEvents<V>`] uses the default generator.
///
/// Each lane counts down the time to its next event, which stays precise in `f32` over
/// any run length. A tick draws a word per lane for every round of events in its
/// sample, so very high rates (several events per sample) cost several rounds. Rates are
/// capped at 1024 events per sample.
#[derive(Debug, Clone, Copy)]
pub struct Poisson<V, G> {
    rng: G,
    rng0: G,
    mean: V,
    next: V,
}

/// [`Poisson`] on the default generator.
pub type PoissonEvents<V> = Poisson<V, Rng<V>>;

#[thermite::no_panic_all]
impl<V: RandomVector + TranscendentalMathWithPolicy, G: WordRng<V::Bits>> Poisson<V, G> {
    /// Events at `rate` Hz per lane (0 or less: never), from time 0.
    #[inline(always)]
    pub fn new(mut rng: G, sample_rate: V, rate: V) -> Self {
        let rng0 = rng.clone();
        let mean = spacing(sample_rate, rate);
        let next = gap::<V, G, DefaultPolicy>(&mut rng, mean);
        Self { rng, rng0, mean, next }
    }

    /// Lane `i` seeded from `seed + i` (its events are the same at any vector width).
    #[inline(always)]
    pub fn seeded(seed: u64, sample_rate: V, rate: V) -> Self
    where
        G: SeedLanes,
    {
        Self::new(G::seeded(seed, V::LANES), sample_rate, rate)
    }

    /// Changes the rate for the gaps drawn from now on. The pending gap keeps its
    /// length, except in lanes that had none (rate 0), which draw one at the new rate.
    #[inline(always)]
    pub fn set_rate(&mut self, sample_rate: V, rate: V) {
        self.mean = spacing(sample_rate, rate);
        // The process has no memory, so a fresh gap from now is exact.
        let waiting = self.next.is_finite();
        if !waiting.all() {
            let g = gap::<V, G, DefaultPolicy>(&mut self.rng, self.mean);
            self.next = waiting.select(self.next, g);
        }
    }

    /// Samples from the start of the next tick to the next event.
    #[inline(always)]
    pub fn time_to_next(&self) -> V {
        self.next
    }

    /// Advances one sample and returns its events, with gaps drawn under policy `P`.
    #[inline(always)]
    pub fn step_p<P: Policy>(&mut self) -> Events<V> {
        let (mut count, mut first) = (V::ZERO, V::ONE);
        loop {
            let due = self.next.cmp_lt(V::ONE);
            if due.none() {
                break;
            }
            first = (due & count.cmp_eq(V::ZERO)).select(self.next, first);
            count = count.add_c(due, V::ONE);
            let g = gap::<V, G, P>(&mut self.rng, self.mean);
            self.next = self.next.add_c(due, g);
        }
        self.next -= V::ONE;
        Events { count, first }
    }
}

#[thermite::no_panic_all]
impl<V: RandomVector + TranscendentalMathWithPolicy, G: WordRng<V::Bits>> Node<V> for Poisson<V, G> {
    // The countdown recurs, with a logarithm per round of events.
    const LATENCY: usize = 4;
    const FMA_OPS: usize = 12;

    /// The number of events in this sample. The input is ignored.
    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, _: V) -> V {
        self.step_p::<P>().count
    }

    /// Back to time 0 and the generator's seeded state. The first gap is redrawn at the
    /// current rate.
    #[inline(always)]
    fn reset(&mut self) {
        self.rng = self.rng0.clone();
        self.next = gap::<V, G, DefaultPolicy>(&mut self.rng, self.mean);
    }
}

/// A Poisson process per lane with a rate that varies per sample, by thinning: candidate
/// events at `rate_max` Hz, each kept with probability `rate / rate_max` for the rate
/// of the sample it falls in. The count over any span is Poisson with mean `sum(rate[n])
/// / fs` over its samples. Rates above `rate_max` are clipped to it.
/// [`ThinnedEvents<V>`] uses the default generator.
#[derive(Debug, Clone, Copy)]
pub struct Thinned<V, G> {
    rng: G,
    rng0: G,
    inv_rate_max: V,
    mean: V,
    next: V,
}

/// [`Thinned`] on the default generator.
pub type ThinnedEvents<V> = Thinned<V, Rng<V>>;

#[thermite::no_panic_all]
impl<V: RandomVector + TranscendentalMathWithPolicy, G: WordRng<V::Bits>> Thinned<V, G> {
    /// Candidates at `rate_max` Hz per lane, from time 0.
    #[inline(always)]
    pub fn new(mut rng: G, sample_rate: V, rate_max: V) -> Self {
        let rng0 = rng.clone();
        let mean = spacing(sample_rate, rate_max);
        let next = gap::<V, G, DefaultPolicy>(&mut rng, mean);
        Self {
            rng,
            rng0,
            inv_rate_max: V::ONE / rate_max,
            mean,
            next,
        }
    }

    /// Lane `i` seeded from `seed + i` (its events are the same at any vector width).
    #[inline(always)]
    pub fn seeded(seed: u64, sample_rate: V, rate_max: V) -> Self
    where
        G: SeedLanes,
    {
        Self::new(G::seeded(seed, V::LANES), sample_rate, rate_max)
    }

    /// Advances one sample at `rate` Hz per lane and returns its kept events, with gaps
    /// drawn under policy `P`.
    #[inline(always)]
    pub fn step_p<P: Policy>(&mut self, rate: V) -> Events<V> {
        let p = rate * self.inv_rate_max;
        let (mut count, mut first) = (V::ZERO, V::ONE);
        loop {
            let due = self.next.cmp_lt(V::ONE);
            if due.none() {
                break;
            }
            let keep = due & distr::bernoulli::<V>(self.rng.next_word(), p);
            first = (keep & count.cmp_eq(V::ZERO)).select(self.next, first);
            count = count.add_c(keep, V::ONE);
            let g = gap::<V, G, P>(&mut self.rng, self.mean);
            self.next = self.next.add_c(due, g);
        }
        self.next -= V::ONE;
        Events { count, first }
    }
}

#[thermite::no_panic_all]
impl<V: RandomVector + TranscendentalMathWithPolicy, G: WordRng<V::Bits>> Node<V> for Thinned<V, G> {
    const LATENCY: usize = 4;
    const FMA_OPS: usize = 14;

    /// The number of kept events in this sample, at the input's rate (Hz).
    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, rate: V) -> V {
        self.step_p::<P>(rate).count
    }

    /// Back to time 0 and the generator's seeded state.
    #[inline(always)]
    fn reset(&mut self) {
        self.rng = self.rng0.clone();
        self.next = gap::<V, G, DefaultPolicy>(&mut self.rng, self.mean);
    }
}
