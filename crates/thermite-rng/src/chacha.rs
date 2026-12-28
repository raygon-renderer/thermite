//! ChaCha8/12/20 keystream generators, one block per lane.
//!
//! D. J. Bernstein, "ChaCha, a variant of Salsa20" (2008). The state layout is
//! the original 64-bit counter + 64-bit stream ("nonce") form used by rand's
//! `StdRng` (`chacha20::ChaCha12Rng`).
//!
//! ChaCha is counter-based, so the lanes split one stream rather than running
//! separate ones: a call computes the `LANES` consecutive blocks
//! `counter .. counter + LANES` at once, word `w` of every block in vector `w`
//! ("block-transposed"). [`ChaCha::fill`] stores them in stream order, so its
//! output is the exact byte stream of the scalar generator for any lane count.

use core::marker::PhantomData;

use thermite::{prelude::*, register::Lanes, simd::FixedWidthSimd as FWS};

use crate::SimdRng;

/// `"expand 32-byte k"` as little-endian words.
const CONSTANTS: [u32; 4] = [
    u32::from_le_bytes(*b"expa"),
    u32::from_le_bytes(*b"nd 3"),
    u32::from_le_bytes(*b"2-by"),
    u32::from_le_bytes(*b"te k"),
];

/// Words per block.
pub const BLOCK_WORDS: usize = 16;

/// Largest lane count [`ChaCha::fill`] stages a partial batch for.
const MAX_LANES: usize = 64;

#[inline(always)]
#[thermite::no_panic]
fn quarter_round<V: UnsignedIntegerVector<Element = u32>, const A: usize, const B: usize, const C: usize, const D: usize>(
    x: &mut [V; 16],
) {
    // The word indices are compile-time constants, so the indexing below cannot fail.
    const { assert!(A < 16 && B < 16 && C < 16 && D < 16) };
    x[A] = x[A] + x[B];
    x[D] = (x[D] ^ x[A]).roli::<16>();
    x[C] = x[C] + x[D];
    x[B] = (x[B] ^ x[C]).roli::<12>();
    x[A] = x[A] + x[B];
    x[D] = (x[D] ^ x[A]).roli::<8>();
    x[C] = x[C] + x[D];
    x[B] = (x[B] ^ x[C]).roli::<7>();
}

/// ChaCha with `DOUBLE_ROUNDS` double rounds (4 = ChaCha8, 6 = ChaCha12,
/// 10 = ChaCha20) over `u32` vectors `V`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChaCha<V, const DOUBLE_ROUNDS: usize> {
    key: [u32; 8],
    counter: u64,
    stream: u64,
    _v: PhantomData<V>,
}

/// ChaCha with 8 rounds.
pub type ChaCha8<V> = ChaCha<V, 4>;
/// ChaCha with 12 rounds, the algorithm of rand's `StdRng`.
pub type ChaCha12<V> = ChaCha<V, 6>;
/// ChaCha with 20 rounds.
pub type ChaCha20<V> = ChaCha<V, 10>;

#[thermite::no_panic_all]
impl<V: UnsignedIntegerVector<Element = u32>, const DOUBLE_ROUNDS: usize> ChaCha<V, DOUBLE_ROUNDS> {
    /// Generator for `key`, stream 0, block 0. Same keystream as
    /// `chacha20::ChaCha{8,12,20}Rng::from_seed(seed)`.
    #[inline(always)]
    pub fn from_seed(seed: [u8; 32]) -> Self {
        let mut key = [0; 8];
        for (k, c) in key.iter_mut().zip(seed.chunks_exact(4)) {
            *k = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        }
        Self::new(key, 0)
    }

    /// Same as `chacha20::ChaCha{8,12,20}Rng::seed_from_u64(seed)`: the key is
    /// expanded from `seed` by rand_core's PCG32 (`SeedableRng::seed_from_u64`).
    #[inline(always)]
    pub fn seed_from_u64(mut seed: u64) -> Self {
        const MUL: u64 = 0x5851_f42d_4c95_7f2d;
        const INC: u64 = 0xa176_54e4_6fbe_17f3;

        let mut key = [0; 8];
        for k in &mut key {
            seed = seed.wrapping_mul(MUL).wrapping_add(INC);
            *k = ((((seed >> 18) ^ seed) >> 27) as u32).rotate_right((seed >> 59) as u32);
        }
        Self::new(key, 0)
    }

    /// Generator for a key in words and a stream id, at block 0.
    #[inline(always)]
    pub fn new(key: [u32; 8], stream: u64) -> Self {
        ChaCha { key, counter: 0, stream, _v: PhantomData }
    }

    /// The next block to be generated.
    #[inline(always)]
    pub fn block_pos(&self) -> u64 {
        self.counter
    }

    /// Seeks to `block`.
    #[inline(always)]
    pub fn set_block_pos(&mut self, block: u64) {
        self.counter = block;
    }

    /// The stream id.
    #[inline(always)]
    pub fn stream(&self) -> u64 {
        self.stream
    }

    /// Switches to `stream` and rewinds to block 0.
    #[inline(always)]
    pub fn set_stream(&mut self, stream: u64) {
        self.stream = stream;
        self.counter = 0;
    }

    /// The next `LANES` blocks, transposed: lane `i` of vector `w` is word `w`
    /// of block `block_pos() + i`.
    #[inline(always)]
    pub fn next_blocks(&mut self) -> [V; BLOCK_WORDS] {
        let base = self.counter;
        self.counter = base.wrapping_add(V::LANES as u64);

        // 64-bit block counter per lane, carried into the high word.
        let lo = V::splat(base as u32);
        let ctr_lo = lo + V::indexed();
        let ctr_hi = V::splat((base >> 32) as u32) + ctr_lo.cmp_lt(lo).select(V::ONE, V::ZERO);

        let init: [V; BLOCK_WORDS] = [
            V::splat(CONSTANTS[0]),
            V::splat(CONSTANTS[1]),
            V::splat(CONSTANTS[2]),
            V::splat(CONSTANTS[3]),
            V::splat(self.key[0]),
            V::splat(self.key[1]),
            V::splat(self.key[2]),
            V::splat(self.key[3]),
            V::splat(self.key[4]),
            V::splat(self.key[5]),
            V::splat(self.key[6]),
            V::splat(self.key[7]),
            ctr_lo,
            ctr_hi,
            V::splat(self.stream as u32),
            V::splat((self.stream >> 32) as u32),
        ];

        let mut x = init;
        for _ in 0..DOUBLE_ROUNDS {
            quarter_round::<V, 0, 4, 8, 12>(&mut x);
            quarter_round::<V, 1, 5, 9, 13>(&mut x);
            quarter_round::<V, 2, 6, 10, 14>(&mut x);
            quarter_round::<V, 3, 7, 11, 15>(&mut x);

            quarter_round::<V, 0, 5, 10, 15>(&mut x);
            quarter_round::<V, 1, 6, 11, 12>(&mut x);
            quarter_round::<V, 2, 7, 8, 13>(&mut x);
            quarter_round::<V, 3, 4, 9, 14>(&mut x);
        }

        for (x, i) in x.iter_mut().zip(init) {
            *x = *x + i;
        }
        x
    }

    /// Fills `out` with the keystream from `block_pos()` in stream order, then
    /// moves to the block after the last one touched (a partly used block is
    /// discarded).
    #[may_panic]
    pub fn fill(&mut self, out: &mut [u32]) {
        assert!(V::LANES <= MAX_LANES, "lane count above MAX_LANES");

        let batch = BLOCK_WORDS * V::LANES;
        let mut chunks = out.chunks_exact_mut(batch);
        for chunk in &mut chunks {
            let blocks = self.next_blocks();
            // SAFETY: `chunk` holds exactly `16 * LANES` words.
            unsafe { V::store_interleaved::<BLOCK_WORDS>(chunk.as_mut_ptr(), blocks) };
        }

        let tail = chunks.into_remainder();
        if !tail.is_empty() {
            let start = self.counter;
            let mut staged = [0u32; BLOCK_WORDS * MAX_LANES];
            let blocks = self.next_blocks();
            // SAFETY: `staged` holds at least `16 * LANES` words.
            unsafe { V::store_interleaved::<BLOCK_WORDS>(staged.as_mut_ptr(), blocks) };
            tail.copy_from_slice(&staged[..tail.len()]);
            self.counter = start.wrapping_add(tail.len().div_ceil(BLOCK_WORDS) as u64);
        }
    }
}

/// Buffered [`SimdRng`] over [`ChaCha`]. Draws hand out each transposed batch
/// one word vector at a time: draw `k` of a batch is word `k` of the batch's
/// blocks, one block per lane. Same keystream words as [`ChaCha::fill`], in a
/// different order. Use `fill` when the scalar stream order matters.
#[derive(Debug, Clone, Copy)]
pub struct ChaChaRng<V, const DOUBLE_ROUNDS: usize> {
    core: ChaCha<V, DOUBLE_ROUNDS>,
    buf: [V; BLOCK_WORDS],
    next: usize,
}

#[thermite::no_panic_all]
impl<V: UnsignedIntegerVector<Element = u32>, const DOUBLE_ROUNDS: usize> ChaChaRng<V, DOUBLE_ROUNDS> {
    /// Buffered generator starting at `core`'s position.
    #[inline(always)]
    pub fn new(core: ChaCha<V, DOUBLE_ROUNDS>) -> Self {
        ChaChaRng { core, buf: [V::ZERO; BLOCK_WORDS], next: BLOCK_WORDS }
    }

    /// The underlying generator, positioned after the buffered batch.
    #[inline(always)]
    pub fn core(&self) -> &ChaCha<V, DOUBLE_ROUNDS> {
        &self.core
    }

    /// Next keystream word vector.
    #[inline(always)]
    pub fn next_u32(&mut self) -> V {
        // `>=` rather than `==`: it bounds the index below with no check.
        if self.next >= BLOCK_WORDS {
            self.buf = self.core.next_blocks();
            self.next = 0;
        }
        let r = self.buf[self.next];
        self.next += 1;
        r
    }
}

#[thermite::no_panic_all]
impl<Width: Lanes, S: FWS<Width>, const DOUBLE_ROUNDS: usize> SimdRng<Width, S>
    for ChaChaRng<Vector<<S as FWS<Width>>::u32xN>, DOUBLE_ROUNDS>
{
    /// One stream for all lanes: [`ChaCha::seed_from_u64`] of lane 0's seed.
    /// The other lanes are ignored.
    #[inline(always)]
    fn reseed(&mut self, seed: Vector<<S as FWS<Width>>::u64xN>) {
        *self = ChaChaRng::new(ChaCha::seed_from_u64(seed.extract::<0>()));
    }

    #[inline(always)]
    fn next_u32(&mut self) -> Vector<<S as FWS<Width>>::u32xN> {
        ChaChaRng::next_u32(self)
    }

    /// Two draws per lane, the first in the low half.
    #[inline(always)]
    fn next_u64(&mut self) -> Vector<<S as FWS<Width>>::u64xN> {
        let lo: Vector<<S as FWS<Width>>::u64xN> = ChaChaRng::next_u32(self).cast();
        let hi: Vector<<S as FWS<Width>>::u64xN> = ChaChaRng::next_u32(self).cast();
        hi.shli::<32>() | lo
    }
}
