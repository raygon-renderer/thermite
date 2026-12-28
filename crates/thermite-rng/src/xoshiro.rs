//! Xoshiro256++ and Xoshiro128++, one independent generator per lane.
//!
//! D. Blackman and S. Vigna, "Scrambled Linear Pseudorandom Number Generators",
//! ACM TOMS 47(4), 2021, with reference code at <https://prng.di.unimi.it/>. These are
//! the algorithms behind rand's `SmallRng`: lane `i` seeded with
//! [`from_seeds`](Xoshiro256PlusPlus::from_seeds)`(seeds)` produces exactly the
//! sequence of `rand::rngs::Xoshiro256PlusPlus::seed_from_u64(seeds[i])`.
//!
//! The state update is linear over GF(2), so a stream cannot cheaply skip ahead
//! by the lane count: every lane runs its own stream. For one seed, use
//! [`from_jumps`](Xoshiro256PlusPlus::from_jumps), which places the lanes
//! `2^128` (Xoshiro128++: `2^64`) steps apart on the seed's sequence, so their
//! streams never overlap in practice.

use thermite::{prelude::*, register::Lanes, simd::FixedWidthSimd as FWS};

use crate::SimdRng;

// `x^J mod p(x)` for the state transition, bit `n` = coefficient of `x^n`, words
// least significant first. Produced by `scripts/xoshiro_jump.py`, which derives
// `p` by Berlekamp-Massey and checks the method against direct stepping.
const JUMP_256: [u64; 4] = [0x180ec6d33cfd0aba, 0xd5a61266f0c9392c, 0xa9582618e03fc9aa, 0x39abdc4529b1661c];
const LONG_JUMP_256: [u64; 4] = [0x76e15d3efefdcbbf, 0xc5004e441c522fb3, 0x77710069854ee241, 0x39109bb02acbe635];
const JUMP_128: [u32; 4] = [0x8764000b, 0xf542d2d3, 0x6fa035c3, 0x77f2db5b];
const LONG_JUMP_128: [u32; 4] = [0xb523952e, 0x0b6f099f, 0xccf5a0ef, 0x1c580662];

/// SplitMix64 increment, as in rand's `seed_from_u64`.
const PHI: u64 = 0x9e3779b97f4a7c15;

/// The `n`-th SplitMix64 output after `seed` (`n` from 1), as in rand's `seed_from_u64`.
#[inline(always)]
#[thermite::no_panic]
fn splitmix64(seed: u64, n: u64) -> u64 {
    let mut z = seed.wrapping_add(PHI.wrapping_mul(n));
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

/// [`splitmix64`] on every lane.
#[inline(always)]
#[thermite::no_panic]
fn splitmix64_v<V: UnsignedIntegerVector<Element = u64>>(seed: V, n: u64) -> V {
    let mut z = seed + V::splat(PHI.wrapping_mul(n));
    z = (z ^ z.shri::<30>()) * V::splat(0xbf58476d1ce4e5b9);
    z = (z ^ z.shri::<27>()) * V::splat(0x94d049bb133111eb);
    z ^ z.shri::<31>()
}

/// The xoshiro state transition shared by the `++`, `**` and `+` scramblers.
#[inline(always)]
#[thermite::no_panic]
fn advance<V: UnsignedIntegerVector, const A: i32, const B: i32>(s: &mut [V; 4]) {
    let t = s[1].shli::<A>();

    s[2] = s[2] ^ s[0];
    s[3] = s[3] ^ s[1];
    s[1] = s[1] ^ s[2];
    s[0] = s[0] ^ s[3];

    s[2] = s[2] ^ t;
    s[3] = s[3].roli::<B>();
}

/// Applies the jump polynomial `poly` to every lane.
#[inline(always)]
#[thermite::no_panic]
fn jump_by<V: UnsignedIntegerVector, const A: i32, const B: i32>(s: &mut [V; 4], poly: [V::Element; 4]) {
    let mut acc = [V::ZERO; 4];

    for word in poly {
        let word = V::splat(word);
        for b in 0..8 * core::mem::size_of::<V::Element>() as u32 {
            // All-ones where bit `b` of the word is set.
            let take = (word >> b) & V::ONE;
            let take = V::ZERO - take;
            for (a, x) in acc.iter_mut().zip(s.iter()) {
                *a = *a ^ (*x & take);
            }
            advance::<V, A, B>(s);
        }
    }

    *s = acc;
}

/// Lanes whose whole state is zero (a fixed point of the transition).
#[inline(always)]
#[thermite::no_panic]
fn zero_lanes<V: UnsignedIntegerVector>(s: &[V; 4]) -> V::Mask {
    (s[0] | s[1] | s[2] | s[3]).cmp_eq(V::ZERO)
}

/// Xoshiro256++ on every `u64` lane.
#[derive(Debug, Clone, Copy)]
pub struct Xoshiro256PlusPlus<V> {
    s: [V; 4],
}

#[thermite::no_panic_all]
impl<V: UnsignedIntegerVector<Element = u64>> Xoshiro256PlusPlus<V> {
    /// Generator from raw per-lane state. A lane whose state is all zero is
    /// replaced by the state of seed 0, as rand's `from_seed` does.
    #[inline(always)]
    pub fn from_state(s: [V; 4]) -> Self {
        let zero = zero_lanes(&s);
        let fallback = Self::from_seed_vector(V::ZERO).s;
        Xoshiro256PlusPlus { s: core::array::from_fn(|i| zero.select(fallback[i], s[i])) }
    }

    /// Lane `i` seeded like `rand::rngs::Xoshiro256PlusPlus::seed_from_u64(seeds[i])`.
    ///
    /// # Panics
    ///
    /// If `seeds` is shorter than the lane count.
    #[may_panic]
    #[inline(always)]
    pub fn from_seeds(seeds: &[u64]) -> Self {
        Self::from_seed_vector(V::from_slice(seeds))
    }

    /// [`from_seeds`](Self::from_seeds) with the seeds in a vector.
    #[inline(always)]
    pub fn from_seed_vector(seeds: V) -> Self {
        Xoshiro256PlusPlus { s: core::array::from_fn(|i| splitmix64_v(seeds, i as u64 + 1)) }
    }

    /// Every lane on the sequence of `seed_from_u64(seed)`, lane `i` jumped `i`
    /// times (`i * 2^128` steps).
    #[inline(always)]
    pub fn from_jumps(seed: u64) -> Self {
        let mut rng = Self::from_seed_vector(V::splat(seed));
        let lane = V::indexed();
        for k in 1..V::LANES as u64 {
            let mut jumped = rng;
            jumped.jump();
            let m = lane.cmp_ge(V::splat(k));
            rng.s = core::array::from_fn(|i| m.select(jumped.s[i], rng.s[i]));
        }
        rng
    }

    /// The per-lane state.
    #[inline(always)]
    pub fn state(&self) -> [V; 4] {
        self.s
    }

    /// Next output of every lane.
    #[inline(always)]
    pub fn next_u64(&mut self) -> V {
        let r = (self.s[0] + self.s[3]).roli::<23>() + self.s[0];
        advance::<V, 17, 45>(&mut self.s);
        r
    }

    /// Advances every lane by `2^128` steps.
    #[inline(always)]
    pub fn jump(&mut self) {
        jump_by::<V, 17, 45>(&mut self.s, JUMP_256);
    }

    /// Advances every lane by `2^192` steps.
    #[inline(always)]
    pub fn long_jump(&mut self) {
        jump_by::<V, 17, 45>(&mut self.s, LONG_JUMP_256);
    }
}

/// Xoshiro128++ on every `u32` lane.
///
/// Native `u32` output, so a draw fills a whole `f32xN`-wide register.
#[derive(Debug, Clone, Copy)]
pub struct Xoshiro128PlusPlus<V> {
    s: [V; 4],
}

#[thermite::no_panic_all]
impl<V: UnsignedIntegerVector<Element = u32>> Xoshiro128PlusPlus<V> {
    /// Generator from raw per-lane state. A lane whose state is all zero is
    /// replaced by the state of seed 0, as rand's `from_seed` does.
    #[inline(always)]
    pub fn from_state(s: [V; 4]) -> Self {
        let zero = zero_lanes(&s);
        let fallback = Self::seed_words(|_| 0);
        Xoshiro128PlusPlus { s: core::array::from_fn(|i| zero.select(fallback[i], s[i])) }
    }

    /// Lane `i` seeded like `rand::rngs::Xoshiro128PlusPlus::seed_from_u64(seeds[i])`.
    ///
    /// # Panics
    ///
    /// If `seeds` is shorter than the lane count.
    #[may_panic]
    #[inline(always)]
    pub fn from_seeds(seeds: &[u64]) -> Self {
        assert!(seeds.len() >= V::LANES, "need one seed per lane");
        Xoshiro128PlusPlus { s: Self::seed_words(|lane| seeds[lane]) }
    }

    /// Two SplitMix64 outputs per lane, each split low half first.
    #[may_panic]
    #[inline(always)]
    fn seed_words(seed: impl Fn(usize) -> u64) -> [V; 4] {
        core::array::from_fn(|w| {
            V::indexed().map(|lane| {
                let z = splitmix64(seed(lane as usize), w as u64 / 2 + 1);
                (z >> (32 * (w % 2))) as u32
            })
        })
    }

    /// Every lane on the sequence of `seed_from_u64(seed)`, lane `i` jumped `i`
    /// times (`i * 2^64` steps).
    #[inline(always)]
    pub fn from_jumps(seed: u64) -> Self {
        let mut rng = Xoshiro128PlusPlus { s: Self::seed_words(|_| seed) };
        let lane = V::indexed();
        for k in 1..V::LANES as u32 {
            let mut jumped = rng;
            jumped.jump();
            let m = lane.cmp_ge(V::splat(k));
            rng.s = core::array::from_fn(|i| m.select(jumped.s[i], rng.s[i]));
        }
        rng
    }

    /// The per-lane state.
    #[inline(always)]
    pub fn state(&self) -> [V; 4] {
        self.s
    }

    /// Next output of every lane.
    #[inline(always)]
    pub fn next_u32(&mut self) -> V {
        let r = (self.s[0] + self.s[3]).roli::<7>() + self.s[0];
        advance::<V, 9, 11>(&mut self.s);
        r
    }

    /// Advances every lane by `2^64` steps.
    #[inline(always)]
    pub fn jump(&mut self) {
        jump_by::<V, 9, 11>(&mut self.s, JUMP_128);
    }

    /// Advances every lane by `2^96` steps.
    #[inline(always)]
    pub fn long_jump(&mut self) {
        jump_by::<V, 9, 11>(&mut self.s, LONG_JUMP_128);
    }
}

#[thermite::no_panic_all]
impl<Width: Lanes, S: FWS<Width>> SimdRng<Width, S> for Xoshiro256PlusPlus<Vector<<S as FWS<Width>>::u64xN>> {
    /// Lane `i` reseeded like rand's `seed_from_u64(seed[i])`.
    #[inline(always)]
    fn reseed(&mut self, seed: Vector<<S as FWS<Width>>::u64xN>) {
        *self = Self::from_seed_vector(seed);
    }

    #[inline(always)]
    fn next_u64(&mut self) -> Vector<<S as FWS<Width>>::u64xN> {
        Xoshiro256PlusPlus::next_u64(self)
    }
}

#[thermite::no_panic_all]
impl<Width: Lanes, S: FWS<Width>> SimdRng<Width, S> for Xoshiro128PlusPlus<Vector<<S as FWS<Width>>::u32xN>> {
    /// Lane `i` reseeded like rand's `seed_from_u64(seed[i])`.
    #[inline(always)]
    fn reseed(&mut self, seed: Vector<<S as FWS<Width>>::u64xN>) {
        let z: [Vector<<S as FWS<Width>>::u64xN>; 2] = core::array::from_fn(|i| splitmix64_v(seed, i as u64 + 1));
        self.s = [z[0].cast(), z[0].shri::<32>().cast(), z[1].cast(), z[1].shri::<32>().cast()];
    }

    #[inline(always)]
    fn next_u32(&mut self) -> Vector<<S as FWS<Width>>::u32xN> {
        Xoshiro128PlusPlus::next_u32(self)
    }

    /// Two draws per lane, the first in the low half, as rand's `next_u64`.
    #[inline(always)]
    fn next_u64(&mut self) -> Vector<<S as FWS<Width>>::u64xN> {
        let lo: Vector<<S as FWS<Width>>::u64xN> = Xoshiro128PlusPlus::next_u32(self).cast();
        let hi: Vector<<S as FWS<Width>>::u64xN> = Xoshiro128PlusPlus::next_u32(self).cast();
        hi.shli::<32>() | lo
    }
}
