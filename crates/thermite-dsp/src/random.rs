//! Random words per lane from `thermite-rng`, for the noise sources.
//!
//! A float vector's random bits come one word per lane, the width of its elements:
//! [`WordRng`] abstracts the generator, [`SeedLanes`] seeds lane `i` from `seed + i` (so a
//! lane's sequence does not depend on the vector width), and [`DefaultRng`] picks
//! xoshiro128++ for `f32` lanes and xoshiro256++ for `f64` lanes: [`Rng<V>`].

use thermite::element::FloatElementWithBits;
use thermite::prelude::*;
use thermite_rng::xoshiro::{Xoshiro128PlusPlus, Xoshiro256PlusPlus};

/// A generator of one random word per lane of `B`. `Clone` so a node can keep its
/// seeded state and return to it on [`Node::reset`](crate::node::Node::reset).
pub trait WordRng<B>: Clone {
    /// The next uniformly random word in every lane.
    fn next_word(&mut self) -> B;
}

/// A generator whose lanes are seeded individually.
pub trait SeedLanes: Sized {
    /// Lane `i` seeded from `seeds[i]`.
    ///
    /// # Panics
    ///
    /// If `seeds` is shorter than the lane count.
    fn from_lane_seeds(seeds: &[u64]) -> Self;

    /// Lane `i` seeded from `seed + i`: lane `i`'s sequence is the same at any vector
    /// width.
    #[inline(always)]
    fn seeded(seed: u64, lanes: usize) -> Self {
        let mut seeds = [0u64; 64];
        assert!(lanes <= seeds.len(), "at most 64 lanes");
        for (i, s) in seeds[..lanes].iter_mut().enumerate() {
            *s = seed.wrapping_add(i as u64);
        }
        Self::from_lane_seeds(&seeds[..lanes])
    }
}

#[thermite::no_panic_all]
impl<B: UnsignedIntegerVector<Element = u32>> WordRng<B> for Xoshiro128PlusPlus<B> {
    #[inline(always)]
    fn next_word(&mut self) -> B {
        self.next_u32()
    }
}

#[thermite::no_panic_all]
impl<B: UnsignedIntegerVector<Element = u32>> SeedLanes for Xoshiro128PlusPlus<B> {
    #[inline(always)]
    fn from_lane_seeds(seeds: &[u64]) -> Self {
        Self::from_seeds(seeds)
    }
}

#[thermite::no_panic_all]
impl<B: UnsignedIntegerVector<Element = u64>> WordRng<B> for Xoshiro256PlusPlus<B> {
    #[inline(always)]
    fn next_word(&mut self) -> B {
        self.next_u64()
    }
}

#[thermite::no_panic_all]
impl<B: UnsignedIntegerVector<Element = u64>> SeedLanes for Xoshiro256PlusPlus<B> {
    #[inline(always)]
    fn from_lane_seeds(seeds: &[u64]) -> Self {
        Self::from_seeds(seeds)
    }
}

/// The default generator for a float element type, over bit vectors `B`.
pub trait DefaultRng: FloatElementWithBits {
    /// The generator over bit vectors `B` with this element's bit width.
    type Rng<B: UnsignedIntegerVector<Element = <Self as FloatElementWithBits>::Bits>>: WordRng<B> + SeedLanes;
}

impl DefaultRng for f32 {
    type Rng<B: UnsignedIntegerVector<Element = u32>> = Xoshiro128PlusPlus<B>;
}

impl DefaultRng for f64 {
    type Rng<B: UnsignedIntegerVector<Element = u64>> = Xoshiro256PlusPlus<B>;
}

/// The default generator for float vector `V`: xoshiro128++ for `f32` lanes,
/// xoshiro256++ for `f64` lanes, one stream per lane.
pub type Rng<V> = <<V as GenericVector>::Element as DefaultRng>::Rng<<V as FloatVectorWithBits>::Bits>;
