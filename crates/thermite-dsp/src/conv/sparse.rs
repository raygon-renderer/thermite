//! Sparse FIR: a few taps spread over a long span (velvet noise, early reflections).

use core::marker::PhantomData;

use thermite::math::policy::Policy;
use thermite::prelude::*;

use crate::node::BlockSliceNode;

/// One tap of a [`SparseFir`]: `gain` times the input `delay` samples ago.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tap<E> {
    /// Delay in samples.
    pub delay: u32,
    /// Amplitude gain.
    pub gain: E,
}

/// Sparse FIR from `I` inputs to `C` outputs: output `c` is `sum_i sum_(taps[c][i])
/// gain * input_i[n - delay]`. `T` holds a tap list: a slice, a `Vec` or an array.
///
/// Lanes are consecutive samples (time lanes): per tap, one gain broadcast and one FMA
/// per vector, eight vectors of output sharing each broadcast, so a tap costs
/// `1 / LANES` FMA per output sample however far back it reaches. Each input keeps a
/// power-of-two ring written twice (at `p` and `p + R`) so every vector read is one
/// contiguous load, wrap or not.
pub struct SparseFir<V, T, const I: usize, const C: usize> {
    taps: [[T; I]; C],
    block: usize,
    /// Ring length per input (power of two, at least the span plus a block).
    rows: usize,
    /// Ring position of the next block's first sample (mod `rows`).
    t: usize,
    _v: PhantomData<V>,
}

/// Region lengths in buffer order: `I` doubled rings, planar output.
#[inline(always)]
fn split<E>(buf: &mut [E], rings: usize, out: usize) -> (&mut [E], &mut [E]) {
    let (r, rest) = buf.split_at_mut(rings);
    (r, &mut rest[..out])
}

#[thermite::no_panic_all]
impl<V: FloatVector, T: AsRef<[Tap<V::Element>]>, const I: usize, const C: usize> SparseFir<V, T, I, C> {
    /// A sparse FIR with tap lists `taps[c][i]` (output `c`, input `i`) and `block`
    /// frames per call (a nonzero multiple of `V::LANES`).
    ///
    /// # Panics
    ///
    /// If `I` or `C` is zero or `block` is not a nonzero multiple of `V::LANES`.
    #[inline(always)]
    #[may_panic]
    pub fn new(taps: [[T; I]; C], block: usize) -> Self {
        assert!(I > 0 && C > 0, "need an input and an output");
        assert!(
            block > 0 && block.is_multiple_of(V::LANES),
            "block must be whole vectors"
        );
        let rows = Self::rows_for(&taps, block);
        Self {
            taps,
            block,
            rows,
            t: 0,
            _v: PhantomData,
        }
    }

    /// The ring length that holds every tap's history: at least the longest delay plus
    /// one block, a power of two.
    #[inline(always)]
    fn rows_for(taps: &[[T; I]; C], block: usize) -> usize {
        let mut span = 0;
        for per_output in taps {
            for list in per_output {
                for tap in list.as_ref() {
                    span = span.max(tap.delay as usize + 1);
                }
            }
        }
        (span + block).next_power_of_two()
    }

    /// The tap lists.
    #[inline(always)]
    pub fn taps(&self) -> &[[T; I]; C] {
        &self.taps
    }

    /// Replaces the tap lists, keeping the history (the delays must fit the ring sized at
    /// construction).
    ///
    /// # Panics
    ///
    /// If a delay is longer than the ring holds.
    #[inline(always)]
    #[may_panic]
    pub fn set_taps(&mut self, taps: [[T; I]; C]) {
        assert!(
            Self::rows_for(&taps, self.block) <= self.rows,
            "taps reach past the ring"
        );
        self.taps = taps;
    }

    #[inline(always)]
    fn ring_len(&self) -> usize {
        2 * self.rows
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector, T: AsRef<[Tap<V::Element>]>, const I: usize, const C: usize> BlockSliceNode<V>
    for SparseFir<V, T, I, C>
{
    #[inline(always)]
    fn inputs(&self) -> usize {
        I
    }

    #[inline(always)]
    fn outputs(&self) -> usize {
        C
    }

    #[inline(always)]
    fn block(&self) -> usize {
        self.block
    }

    #[inline(always)]
    fn buffer_len(&self) -> usize {
        I * self.ring_len() + C * self.block
    }

    #[inline(always)]
    #[may_panic]
    fn process_p<P: Policy>(&mut self, buf: &mut [V::Element], input: &[V::Element], output: &mut [V::Element]) {
        let (b, r, len) = (self.block, self.rows, self.ring_len());
        assert_eq!(input.len(), b * I, "input must be one block of frames");
        assert_eq!(output.len(), b * C, "output must be one block of frames");
        let (rings, planar) = split(buf, I * len, C * b);

        // Write the block into each ring twice, at `p` and `p + R`.
        for i in 0..I {
            let ring = &mut rings[i * len..][..len];
            for n in 0..b {
                let p = (self.t + n) & (r - 1);
                let x = input[n * I + i];
                ring[p] = x;
                ring[p + r] = x;
            }
        }
        for c in 0..C {
            sparse_block::<V, T, I>(&self.taps[c], rings, r, self.t, &mut planar[c * b..][..b]);
        }
        for c in 0..C {
            let y = &planar[c * b..][..b];
            for n in 0..b {
                output[n * C + c] = y[n];
            }
        }
        self.t = (self.t + b) & (r - 1);
    }

    // Slices the caller's buffer, checked.
    #[inline(always)]
    #[may_panic]
    fn reset(&mut self, buf: &mut [V::Element]) {
        let len = self.buffer_len();
        buf[..len].fill(V::Element::ZERO);
        self.t = 0;
    }
}

/// `y[n] = sum_i sum_(taps[i]) gain * x_i[t + n - delay]` over the block, `x_i` the
/// doubled ring `i` of length `2 r` in `rings`.
#[thermite::dispatch(V, outline)]
fn sparse_block<V: FloatVector, T: AsRef<[Tap<V::Element>]>, const I: usize>(
    taps: &[T; I],
    rings: &[V::Element],
    r: usize,
    t: usize,
    y: &mut [V::Element],
) {
    let l = V::LANES;
    // Every read starts below `r` and spans at most one block (`<= r`): inside `2 r`.
    assert!(
        r.is_power_of_two() && y.len() <= r && y.len().is_multiple_of(l),
        "malformed sparse FIR layout"
    );
    // Checked, so the kernel is sound on its own: a wrapped size would pass a short slice.
    let rings_len = match I.checked_mul(2) {
        Some(e) => e.checked_mul(r),
        None => None,
    };
    assert!(matches!(rings_len, Some(e) if rings.len() >= e), "rings too short");
    let mut n = 0;
    while n + 8 * l <= y.len() {
        sparse_tile::<V, T, I, 8>(taps, rings, r, t, y, n);
        n += 8 * l;
    }
    while n + 4 * l <= y.len() {
        sparse_tile::<V, T, I, 4>(taps, rings, r, t, y, n);
        n += 4 * l;
    }
    while n < y.len() {
        sparse_tile::<V, T, I, 1>(taps, rings, r, t, y, n);
        n += l;
    }
}

/// [`sparse_block`] for `K` output vectors from sample `n`, sharing each tap's broadcast.
#[inline(always)]
#[thermite::no_panic]
fn sparse_tile<V: FloatVector, T: AsRef<[Tap<V::Element>]>, const I: usize, const K: usize>(
    taps: &[T; I],
    rings: &[V::Element],
    r: usize,
    t: usize,
    y: &mut [V::Element],
    n: usize,
) {
    let l = V::LANES;
    let mut acc = [V::ZERO; K];
    for (i, list) in taps.iter().enumerate() {
        let Some(ring) = rings.get(i * 2 * r..) else {
            break;
        };
        let ring = ring.as_ptr();
        for tap in list.as_ref() {
            let p = (t + n).wrapping_sub(tap.delay as usize) & (r - 1);
            let g = V::splat(tap.gain);
            // SAFETY: `sparse_block` asserted the rings hold `I` doubled rings of `2 r`,
            // and `p < r` and `p + K l <= r + y.len() <= 2 r`.
            unsafe {
                let x = ring.add(p);
                for q in 0..K {
                    acc[q] = g.mul_adde(V::load_unaligned(x.add(q * l)), acc[q]);
                }
            }
        }
    }
    for (a, out) in acc.iter().zip(y.get_mut(n..).unwrap_or_default().chunks_exact_mut(l)) {
        a.copy_to_slice(out);
    }
}
