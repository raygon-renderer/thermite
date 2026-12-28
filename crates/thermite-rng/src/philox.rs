//! Philox4x32, a counter-based generator, on `u32` lanes.
//!
//! J. K. Salmon, M. A. Moraes, R. O. Dror and D. E. Shaw, "Parallel Random
//! Numbers: As Easy as 1, 2, 3", SC 2011. Checked against the Random123 known-answer vectors
//! (`tests/kat_vectors`, <https://github.com/DEShawResearch/random123>).
//!
//! [`philox4x32`] is a pure function of a 128-bit counter and a 64-bit key, so
//! any key is valid and each lane may carry its own counter and key: draws can
//! be addressed by coordinates instead of a stream position. [`Philox4x32Rng`]
//! is a stream over consecutive counters, lane `i` at `base + i`.

use thermite::{prelude::*, register::Lanes, simd::FixedWidthSimd as FWS};

use crate::SimdRng;
use crate::layout::BufCursor;

/// Round multipliers (`PHILOX_M4x32_0`, `PHILOX_M4x32_1`).
const M: [u32; 2] = [0xD251_1F53, 0xCD9E_8D57];

/// Key increments (`PHILOX_W32_0` golden ratio, `PHILOX_W32_1` sqrt(3) - 1).
const W: [u32; 2] = [0x9E37_79B9, 0xBB67_AE85];

/// Random123's default round count.
pub const DEFAULT_ROUNDS: usize = 10;

/// Philox4x32 with `ROUNDS` rounds: four output words per lane for counter
/// words `ctr` and key words `key`.
#[inline(always)]
#[thermite::no_panic]
pub fn philox4x32<V: UnsignedIntegerVector<Element = u32>, const ROUNDS: usize>(mut ctr: [V; 4], mut key: [V; 2]) -> [V; 4] {
    let (m0, m1) = (V::splat(M[0]), V::splat(M[1]));

    for r in 0..ROUNDS {
        if r > 0 {
            key = [key[0] + V::splat(W[0]), key[1] + V::splat(W[1])];
        }

        let (lo0, hi0) = (ctr[0].mullo(m0), ctr[0].mulhi(m0));
        let (lo1, hi1) = (ctr[2].mullo(m1), ctr[2].mulhi(m1));

        ctr = [hi1 ^ ctr[1] ^ key[0], lo1, hi0 ^ ctr[3] ^ key[1], lo0];
    }

    ctr
}

/// Splits a 128-bit counter into lane counters `base + i`, as four words.
#[inline(always)]
#[thermite::no_panic]
fn lane_counters<V: UnsignedIntegerVector<Element = u32>>(base: u128) -> [V; 4] {
    let b = [base as u32, (base >> 32) as u32, (base >> 64) as u32, (base >> 96) as u32];

    // `+ i` with i < LANES only carries out of a word that wrapped.
    let c0 = V::splat(b[0]) + V::indexed();
    let mut carry = c0.cmp_lt(V::splat(b[0]));
    let mut out = [c0, V::ZERO, V::ZERO, V::ZERO];
    for w in 1..4 {
        let c = V::splat(b[w]) + carry.select(V::ONE, V::ZERO);
        carry = carry & c.cmp_eq(V::ZERO);
        out[w] = c;
    }
    out
}

/// A Philox4x32 stream: every draw evaluates `LANES` consecutive counters and
/// hands their four words out one vector at a time.
///
/// Lane `i` of the `k`-th draw after a refill is word `k` of counter
/// `base + i`. The key is the same on every lane.
#[derive(Debug, Clone, Copy)]
pub struct Philox4x32Rng<V, const ROUNDS: usize = DEFAULT_ROUNDS> {
    key: [u32; 2],
    counter: u128,
    buf: [V; 4],
    cursor: BufCursor<4>,
}

#[thermite::no_panic_all]
impl<V: UnsignedIntegerVector<Element = u32>, const ROUNDS: usize> Philox4x32Rng<V, ROUNDS> {
    /// Stream for `key` (low word first) starting at counter 0.
    #[inline(always)]
    pub fn new(key: u64) -> Self {
        Philox4x32Rng {
            key: [key as u32, (key >> 32) as u32],
            counter: 0,
            buf: [V::ZERO; 4],
            cursor: BufCursor::empty(),
        }
    }

    /// The next counter to be evaluated (buffered words already drawn from).
    #[inline(always)]
    pub fn counter(&self) -> u128 {
        self.counter
    }

    /// Seeks to `counter` and drops any buffered words.
    #[inline(always)]
    pub fn set_counter(&mut self, counter: u128) {
        self.counter = counter;
        self.cursor.reset();
    }

    /// The next `LANES` counters' four output words, lane `i` = counter
    /// `counter() + i`, bypassing the buffer.
    #[inline(always)]
    pub fn next_block(&mut self) -> [V; 4] {
        let ctr = lane_counters::<V>(self.counter);
        self.counter = self.counter.wrapping_add(V::LANES as u128);
        philox4x32::<V, ROUNDS>(ctr, [V::splat(self.key[0]), V::splat(self.key[1])])
    }

    /// Next output word vector.
    #[inline(always)]
    pub fn next_u32(&mut self) -> V {
        if self.cursor.is_empty() {
            self.buf = self.next_block();
            self.cursor.rewind();
        }
        self.buf[self.cursor.take()]
    }
}

#[thermite::no_panic_all]
impl<Width: Lanes, S: FWS<Width>, const ROUNDS: usize> SimdRng<Width, S>
    for Philox4x32Rng<Vector<<S as FWS<Width>>::u32xN>, ROUNDS>
{
    /// One stream for all lanes: lane 0's seed as the key, counter 0.
    #[inline(always)]
    fn reseed(&mut self, seed: Vector<<S as FWS<Width>>::u64xN>) {
        *self = Philox4x32Rng::new(seed.extract::<0>());
    }

    #[inline(always)]
    fn next_u32(&mut self) -> Vector<<S as FWS<Width>>::u32xN> {
        Philox4x32Rng::next_u32(self)
    }

    /// Two draws per lane, the first in the low half.
    #[inline(always)]
    fn next_u64(&mut self) -> Vector<<S as FWS<Width>>::u64xN> {
        let lo: Vector<<S as FWS<Width>>::u64xN> = Philox4x32Rng::next_u32(self).cast();
        let hi: Vector<<S as FWS<Width>>::u64xN> = Philox4x32Rng::next_u32(self).cast();
        hi.shli::<32>() | lo
    }
}
