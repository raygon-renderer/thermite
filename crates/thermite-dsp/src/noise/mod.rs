//! Noise sources.
//!
//! [`Noise`] is white noise from a counter per lane run through a 32-bit hash: it
//! reproduces fundsp's output sample for sample. [`pink`] and [`brown`] filter it.
//! [`White`], [`Gauss`] and [`GaussFast`] draw from `thermite-rng`
//! generators ([`crate::random`]), one independent stream per lane.
//!
//! Also here: [`Mls`] (maximum-length binary sequences), [`Hold`] (sample and hold at
//! random intervals), and in [`procedural`] value and fractal noise for
//! control signals ([`ValueNoise`]).

use core::marker::PhantomData;

use num_traits::NumCast;
use thermite::math::policy::Policy;
use thermite::math::{TranscendentalMath, TranscendentalMathWithPolicy};
use thermite::prelude::*;
use thermite_rng::distr::{self, RandomVector};

use crate::filter::{FirstOrder, FirstOrderCoefs, Pinkpass};
use crate::math::{hash1, int};
use crate::node::Node;
use crate::random::{Rng, SeedLanes, WordRng};

pub mod procedural;

pub use procedural::{Ease, Eased, FractalEaseNoise, FractalNoise, Interpolation, Spline, ValueNoise};

/// Keeps the low 32 bits, so 64-bit lanes follow the same sequence as 32-bit ones.
#[inline(always)]
#[thermite::no_panic]
fn low32<B: UnsignedIntegerVector>(x: B) -> B
where
    B::Element: NumCast,
{
    if core::mem::size_of::<B::Element>() > 4 {
        x & B::splat(int(u32::MAX))
    } else {
        x
    }
}

/// A 32-bit hash after degski: three rounds of
/// `(x ^ (x >> 16)) * 0x45d9f3b`, on 32-bit values.
#[inline(always)]
#[thermite::no_panic]
pub fn hash32x<B: UnsignedIntegerVector>(x: B) -> B
where
    B::Element: NumCast,
{
    let m = B::splat(int(0x45d_9f3b));
    let x = low32((x ^ x.shri::<16>()).mullo(m));
    let x = low32((x ^ x.shri::<16>()).mullo(m));
    low32((x ^ x.shri::<16>()).mullo(m))
}

/// White noise, uniform in -1...1 on a 24-bit grid: per sample
/// `state += 1; out = (hash32x(state) >> 8) * 2 / (2^24 - 1) - 1`.
///
/// A source: [`tick`](Node::tick) ignores its input. Lanes seeded by nearby counters
/// play time-shifted copies of one sequence, so give each lane an unrelated seed
/// ([`seeded`](Self::seeded) does).
pub struct Noise<V: FloatVectorWithBits> {
    state: V::Bits,
    state0: V::Bits,
}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits> Clone for Noise<V> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

impl<V: FloatVectorWithBits> Copy for Noise<V> {}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits> Noise<V>
where
    <V::Bits as GenericVector>::Element: NumCast,
{
    /// Noise from per-lane 32-bit counter states.
    #[inline(always)]
    pub fn new(state: V::Bits) -> Self {
        let state = low32(state);
        Self { state, state0: state }
    }

    /// Noise with lane `i` seeded from `hash1(seed + i)`, folded to 32 bits as
    /// `(h ^ (h >> 32)) as u32`.
    #[inline(always)]
    pub fn seeded(seed: u64) -> Self {
        Self::new(lane_states::<V>(seed, |h| h))
    }
}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits> Node<V> for Noise<V>
where
    <V::Bits as GenericVector>::Element: NumCast,
{
    // The counter add is the only recurrence, with three integer multiplies of work.
    const LATENCY: usize = 1;
    const FMA_OPS: usize = 4;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, _: V) -> V {
        self.state = low32(self.state + V::Bits::splat(int(1)));
        let z: V = thermite::const_splat!(ratio <V::Element>: 2 / 16777215);
        hash32x(self.state).shri::<8>().cast::<V>() * z - V::ONE
    }

    #[inline(always)]
    fn reset(&mut self) {
        self.state = self.state0;
    }
}

/// Pink noise (falling 3 dB per octave): white noise through [`Pinkpass`].
#[inline(always)]
#[thermite::no_panic]
pub fn pink<V: FloatVectorWithBits>(seed: u64) -> (Noise<V>, Pinkpass<V>)
where
    <V::Bits as GenericVector>::Element: NumCast,
{
    (Noise::seeded(seed), Pinkpass::new())
}

/// Brown noise (falling 6 dB per octave): white noise through a 10 Hz one-pole lowpass,
/// scaled by an empirical 13.7.
#[inline(always)]
#[thermite::no_panic]
pub fn brown<V: FloatVectorWithBits + TranscendentalMath>(sample_rate: V, seed: u64) -> (Noise<V>, FirstOrder<V>)
where
    <V::Bits as GenericVector>::Element: NumCast,
{
    let cutoff: V = thermite::const_splat!(int <V::Element>: 10);
    let mut coefs = FirstOrderCoefs::<V>::lowpole_v(sample_rate, cutoff);
    coefs.b0 *= thermite::const_splat!(ratio <V::Element>: 137 / 10);
    (Noise::seeded(seed), FirstOrder::new(coefs))
}

/// White noise, uniform in [-1, 1) at full mantissa resolution, from a `thermite-rng`
/// generator `G` (one stream per lane). [`WhiteNoise<V>`] uses [`Rng<V>`].
#[derive(Debug, Clone, Copy)]
pub struct White<V, G> {
    rng: G,
    rng0: G,
    _v: PhantomData<V>,
}

/// Standard normal noise by Box-Muller ([`distr::normal_pair`]): each pair of words gives
/// two normals, so a transcendental pair every other sample. [`GaussNoise<V>`] uses
/// [`Rng<V>`].
#[derive(Debug, Clone, Copy)]
pub struct Gauss<V, G> {
    rng: G,
    rng0: G,
    spare: V,
    have_spare: bool,
}

/// Approximately normal noise from one word per sample, integer ops and one FMA
/// ([`distr::normal_fast`]: Irwin-Hall of four quarter-words, bounded at about 3.46
/// sigma). For noise that is filtered afterwards. [`GaussFastNoise<V>`] uses [`Rng<V>`].
#[derive(Debug, Clone, Copy)]
pub struct GaussFast<V, G> {
    rng: G,
    rng0: G,
    _v: PhantomData<V>,
}

/// [`White`] on the default generator.
pub type WhiteNoise<V> = White<V, Rng<V>>;
/// [`Gauss`] on the default generator.
pub type GaussNoise<V> = Gauss<V, Rng<V>>;
/// [`GaussFast`] on the default generator.
pub type GaussFastNoise<V> = GaussFast<V, Rng<V>>;

#[thermite::no_panic_all]
impl<V: RandomVector, G: WordRng<V::Bits>> White<V, G> {
    /// Noise drawn from `rng`, one word per lane per sample.
    #[inline(always)]
    pub fn new(rng: G) -> Self {
        Self {
            rng0: rng.clone(),
            rng,
            _v: PhantomData,
        }
    }

    /// Lane `i` seeded from `seed + i` (its sequence is the same at any vector width).
    #[inline(always)]
    pub fn seeded(seed: u64) -> Self
    where
        G: SeedLanes,
    {
        Self::new(G::seeded(seed, V::LANES))
    }
}

#[thermite::no_panic_all]
impl<V: RandomVector, G: WordRng<V::Bits>> Gauss<V, G> {
    /// Noise drawn from `rng`.
    #[inline(always)]
    pub fn new(rng: G) -> Self {
        Self {
            rng0: rng.clone(),
            rng,
            spare: V::ZERO,
            have_spare: false,
        }
    }

    /// Lane `i` seeded from `seed + i` (its sequence is the same at any vector width).
    #[inline(always)]
    pub fn seeded(seed: u64) -> Self
    where
        G: SeedLanes,
    {
        Self::new(G::seeded(seed, V::LANES))
    }
}

#[thermite::no_panic_all]
impl<V: RandomVector, G: WordRng<V::Bits>> GaussFast<V, G> {
    /// Noise drawn from `rng`, one word per lane per sample.
    #[inline(always)]
    pub fn new(rng: G) -> Self {
        Self {
            rng0: rng.clone(),
            rng,
            _v: PhantomData,
        }
    }

    /// Lane `i` seeded from `seed + i` (its sequence is the same at any vector width).
    #[inline(always)]
    pub fn seeded(seed: u64) -> Self
    where
        G: SeedLanes,
    {
        Self::new(G::seeded(seed, V::LANES))
    }
}

#[thermite::no_panic_all]
impl<V: RandomVector, G: WordRng<V::Bits>> Node<V> for White<V, G> {
    // xoshiro's state update: a handful of integer ops, no FMAs.
    const LATENCY: usize = 2;
    const FMA_OPS: usize = 1;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, _: V) -> V {
        distr::uniform_pm1::<V>(self.rng.next_word())
    }

    #[inline(always)]
    fn reset(&mut self) {
        self.rng = self.rng0.clone();
    }
}

#[thermite::no_panic_all]
impl<V: RandomVector + TranscendentalMathWithPolicy, G: WordRng<V::Bits>> Node<V> for Gauss<V, G> {
    const LATENCY: usize = 2;
    const FMA_OPS: usize = 30;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, _: V) -> V {
        if self.have_spare {
            self.have_spare = false;
            return self.spare;
        }
        let (b1, b2) = (self.rng.next_word(), self.rng.next_word());
        let (a, b) = distr::normal_pair_p::<V, P>(b1, b2);
        (self.spare, self.have_spare) = (b, true);
        a
    }

    #[inline(always)]
    fn reset(&mut self) {
        self.rng = self.rng0.clone();
        (self.spare, self.have_spare) = (V::ZERO, false);
    }
}

#[thermite::no_panic_all]
impl<V: RandomVector, G: WordRng<V::Bits>> Node<V> for GaussFast<V, G> {
    const LATENCY: usize = 2;
    const FMA_OPS: usize = 1;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, _: V) -> V {
        distr::normal_fast::<V>(self.rng.next_word())
    }

    #[inline(always)]
    fn reset(&mut self) {
        self.rng = self.rng0.clone();
    }
}

/// Per-lane 32-bit states from one seed: lane `i` gets `hash1(seed + i)` folded to 32
/// bits, then `map`.
#[inline(always)]
fn lane_states<V: FloatVectorWithBits>(seed: u64, map: impl Fn(u32) -> u32) -> V::Bits
where
    <V::Bits as GenericVector>::Element: NumCast,
{
    let mut state = V::Bits::splat(int(0));
    for i in 0..V::LANES {
        let h = hash1(seed.wrapping_add(i as u64));
        state = state.insertv(i, int(map((h ^ (h >> 32)) as u32)));
    }
    state
}

/// Maximum-length-sequence feedback taps, for register lengths 1...31.
const MLS_POLY: [u32; 31] = [
    0b1,
    0b11,
    0b110,
    0b1100,
    0b10100,
    0b110000,
    0b1001000,
    0b10111000,
    0b100010000,
    0b1001000000,
    0b10100000000,
    0b110010100000,
    0b1101100000000,
    0b11000010001000,
    0b110000000000000,
    0b1101000000001000,
    0b10010000000000000,
    0b100000010000000000,
    0b1100011000000000000,
    0b10010000000000000000,
    0b101000000000000000000,
    0b1100000000000000000000,
    0b10000100000000000000000,
    0b111000010000000000000000,
    0b1001000000000000000000000,
    0b10000000000000000000100011,
    0b100000000000000000000010011,
    0b1001000000000000000000000000,
    0b10100000000000000000000000000,
    0b100000000000000000000000101001,
    0b1001000000000000000000000000000,
];

/// The feedback taps [`Mls`] uses for register length `n` (1...31): bit `i` feeds back the
/// register bit `i`.
///
/// # Panics
///
/// If `n` is outside 1...31.
pub fn mls_taps(n: u32) -> u32 {
    assert!((1..=31).contains(&n), "register length 1...31");
    MLS_POLY[(n - 1) as usize]
}

/// Maximum-length sequence (binary noise, -1 or 1, period `2^n - 1`):
/// a Fibonacci shift register per lane, `s = ((s << 1) | parity(taps & s)) & (2^n - 1)`,
/// output bit `n - 1`.
pub struct Mls<V: FloatVectorWithBits> {
    s: V::Bits,
    n: u32,
    s0: V::Bits,
}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits> Clone for Mls<V> {
    #[inline(always)]
    fn clone(&self) -> Self {
        Self {
            s: self.s,
            n: self.n,
            s0: self.s0,
        }
    }
}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits> Mls<V>
where
    <V::Bits as GenericVector>::Element: NumCast,
{
    /// Register length `n` (1...31). Lane `i` starts at `1 + h % (2^n - 1)` for a 32-bit
    /// hash `h` of `seed + i`.
    #[inline(always)]
    #[may_panic]
    pub fn new(n: u32, seed: u64) -> Self {
        assert!((1..=31).contains(&n), "register length 1...31");
        let len = (1u32 << n) - 1;
        let s = lane_states::<V>(seed, |h| 1 + h % len);
        Self { s, n, s0: s }
    }

    /// Period of the sequence, `2^n - 1`.
    #[inline(always)]
    pub fn period(&self) -> u32 {
        (1 << self.n) - 1
    }
}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits> Node<V> for Mls<V>
where
    <V::Bits as GenericVector>::Element: NumCast,
{
    const LATENCY: usize = 6;
    const FMA_OPS: usize = 2;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, _: V) -> V {
        let one = V::Bits::splat(int(1));
        let bit = (self.s >> (self.n - 1)) & one;
        let parity = (V::Bits::splat(int(MLS_POLY[(self.n - 1) as usize])) & self.s).count_ones() & one;
        self.s = ((self.s << 1u32) | parity) & V::Bits::splat(int(self.period()));
        bit.cast::<V>().mul_adde(V::TWO, -V::ONE)
    }

    #[inline(always)]
    fn reset(&mut self) {
        self.s = self.s0;
    }
}

/// Sample and hold with random hold times: holds its input, then
/// every `r.mix(1 - variability, 1 + variability) / frequency` seconds (`r` uniform
/// in 0...1) takes a new sample.
///
/// fundsp draws `r` from its `funutd` generator and keeps an absolute f64 clock. Here
/// `r` comes from the [`Noise`] hash and each lane counts down the time to its next
/// sample, which stays precise in f32. A lane samples once the next sampling time is
/// under half a sample away, so instants round to the nearest sample (fundsp's `t >=
/// next_t` rounds up, and its accumulated clock can land a hair short and fire a sample
/// late). The carried remainder keeps the average rate exact.
pub struct Hold<V: FloatVectorWithBits> {
    /// New samples per second, per lane.
    pub frequency: V,
    /// Spread of the hold times, 0...1.
    pub variability: V,
    hold: V,
    remaining: V,
    sample_duration: V,
    rng: V::Bits,
    rng0: V::Bits,
}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits> Hold<V>
where
    <V::Bits as GenericVector>::Element: NumCast,
{
    /// A hold at sample rate `sample_rate` Hz that samples its input on the first tick.
    /// Lane `i`'s hold times hash from `seed + i`.
    #[inline(always)]
    pub fn new(sample_rate: V, frequency: V, variability: V, seed: u64) -> Self {
        let rng = lane_states::<V>(seed, |h| h);
        Self {
            frequency,
            variability,
            hold: V::ZERO,
            remaining: V::ZERO,
            sample_duration: V::ONE / sample_rate,
            rng,
            rng0: rng,
        }
    }
}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits> Node<V> for Hold<V>
where
    <V::Bits as GenericVector>::Element: NumCast,
{
    const LATENCY: usize = 8;
    const FMA_OPS: usize = 8;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        self.rng = low32(self.rng + V::Bits::splat(int(1)));
        let r = hash32x(self.rng).shri::<8>().cast::<V>() * thermite::const_splat!(ratio <V::Element>: 1 / 16777216);
        // A sample taken at frequency 0 has no end: take the next one once there is a rate.
        let stalled = self.frequency.cmp_gt(V::ZERO) & !self.remaining.is_finite();
        let remaining = stalled.select(V::ZERO, self.remaining);
        let due = remaining.cmp_lt(self.sample_duration * V::HALF);
        let interval = r.mix(V::ONE - self.variability, V::ONE + self.variability) / self.frequency;
        self.hold = due.select(x, self.hold);
        self.remaining = due.select(remaining + interval, remaining) - self.sample_duration;
        self.hold
    }

    #[inline(always)]
    fn reset(&mut self) {
        (self.hold, self.remaining, self.rng) = (V::ZERO, V::ZERO, self.rng0);
    }
}
