//! Direct-form FIR convolution with time in lanes.

use core::marker::PhantomData;

use thermite::math::policy::Policy;
use thermite::prelude::*;

use crate::node::BlockSliceNode;

/// Direct-form FIR: one input, `outputs` responses of up to `taps` taps each, `block`
/// frames per call (a whole number of vectors).
///
/// Lanes are consecutive samples: each vector of outputs is `sum_k h[k] x[n - k ..]`,
/// one unaligned load and one FMA per tap, with four vectors in flight per tap so the
/// FMA chains overlap. Costs `taps / LANES` FMAs per sample per output. For long
/// responses use [`Upols`](super::Upols), or this for the head and `Upols` for the rest.
///
/// Taps live in the buffer and survive [`reset`](BlockSliceNode::reset). Load them with
/// [`set_taps`](Self::set_taps).
pub struct DirectFir<V> {
    taps: usize,
    outputs: usize,
    block: usize,
    _v: PhantomData<V>,
}

/// Region lengths in buffer order: taps, input history, planar output.
#[inline(always)]
fn split<E>(buf: &mut [E], lens: [usize; 3]) -> [&mut [E]; 3] {
    let (taps, rest) = buf.split_at_mut(lens[0]);
    let (hist, rest) = rest.split_at_mut(lens[1]);
    [taps, hist, &mut rest[..lens[2]]]
}

#[thermite::no_panic_all]
impl<V: FloatVector> DirectFir<V> {
    /// `outputs` responses of `taps` taps each, processed `block` frames per call. Load
    /// each response with [`set_taps`](Self::set_taps) before the first call.
    ///
    /// # Panics
    ///
    /// If `taps` or `outputs` is zero, or `block` is not a nonzero multiple of
    /// `V::LANES`.
    #[inline(always)]
    #[may_panic]
    pub fn new(taps: usize, outputs: usize, block: usize) -> Self {
        assert!(taps > 0 && outputs > 0, "taps and outputs must be nonzero");
        assert!(
            block > 0 && block.is_multiple_of(V::LANES),
            "block must be whole vectors"
        );
        Self {
            taps,
            outputs,
            block,
            _v: PhantomData,
        }
    }

    #[inline(always)]
    fn lens(&self) -> [usize; 3] {
        [
            self.outputs * self.taps,
            self.taps - 1 + self.block,
            self.outputs * self.block,
        ]
    }

    /// Loads output `output`'s taps (at most `taps`, the rest are zero).
    ///
    /// # Panics
    ///
    /// If `output` is out of range or `h` is too long.
    #[inline(always)]
    #[may_panic]
    pub fn set_taps(&mut self, buf: &mut [V::Element], output: usize, h: &[V::Element]) {
        assert!(output < self.outputs, "output out of range");
        assert!(h.len() <= self.taps, "more taps than the filter holds");
        let [taps, ..] = split(buf, self.lens());
        let row = &mut taps[output * self.taps..][..self.taps];
        row.fill(V::Element::ZERO);
        row[..h.len()].copy_from_slice(h);
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> BlockSliceNode<V> for DirectFir<V> {
    #[inline(always)]
    fn inputs(&self) -> usize {
        1
    }

    #[inline(always)]
    fn outputs(&self) -> usize {
        self.outputs
    }

    #[inline(always)]
    fn block(&self) -> usize {
        self.block
    }

    #[inline(always)]
    fn buffer_len(&self) -> usize {
        self.lens().iter().sum()
    }

    #[inline(always)]
    #[may_panic]
    fn process_p<P: Policy>(&mut self, buf: &mut [V::Element], input: &[V::Element], output: &mut [V::Element]) {
        let (b, c_n, len) = (self.block, self.outputs, self.taps);
        assert_eq!(input.len(), b, "input must be one block");
        assert_eq!(output.len(), b * c_n, "output must be one block of frames");
        let [taps, hist, planar] = split(buf, self.lens());

        // hist[i] is the input `len - 1 - i` samples before this block's first.
        hist[len - 1..].copy_from_slice(input);
        for c in 0..c_n {
            fir::<V>(&taps[c * len..][..len], hist, &mut planar[c * b..][..b]);
        }
        hist.copy_within(b.., 0);

        for c in 0..c_n {
            let y = &planar[c * b..][..b];
            for t in 0..b {
                output[t * c_n + c] = y[t];
            }
        }
    }

    // Splits the caller's buffer, checked.
    #[inline(always)]
    #[may_panic]
    fn reset(&mut self, buf: &mut [V::Element]) {
        let [_, hist, planar] = split(buf, self.lens());
        hist.fill(V::Element::ZERO);
        planar.fill(V::Element::ZERO);
    }
}

/// `y[n] = sum_k h[k] hist[n + len - 1 - k]` for every `n < y.len()`.
#[thermite::dispatch(V, outline)]
fn fir<V: FloatVector>(h: &[V::Element], hist: &[V::Element], y: &mut [V::Element]) {
    let l = V::LANES;
    // These bounds make every load in `fir_tile` in range, so it reads unchecked: a
    // bounds check per load would be a scheduling barrier in the tap loop.
    assert!(!h.is_empty() && y.len().is_multiple_of(l), "malformed filter layout");
    assert!(hist.len() >= h.len() - 1 + y.len(), "history too short");
    let mut n = 0;
    while n + 8 * l <= y.len() {
        fir_tile::<V, 8>(h, hist, y, n);
        n += 8 * l;
    }
    while n + 4 * l <= y.len() {
        fir_tile::<V, 4>(h, hist, y, n);
        n += 4 * l;
    }
    while n < y.len() {
        fir_tile::<V, 1>(h, hist, y, n);
        n += l;
    }
}

/// [`fir`] for `K` output vectors from sample `n`, sharing each tap's broadcast.
#[inline(always)]
#[thermite::no_panic]
fn fir_tile<V: FloatVector, const K: usize>(h: &[V::Element], hist: &[V::Element], y: &mut [V::Element], n: usize) {
    let (l, len) = (V::LANES, h.len());
    let mut acc = [V::ZERO; K];
    for (k, &hk) in h.iter().enumerate() {
        let tap = V::splat(hk);
        // SAFETY: `fir` asserted `hist.len() >= len - 1 + y.len()`, and `n + K l <=
        // y.len()`, so the `K l` elements from `n + len - 1 - k` are in range.
        unsafe {
            let x = hist.as_ptr().add(n + len - 1 - k);
            for q in 0..K {
                acc[q] = tap.mul_adde(V::load_unaligned(x.add(q * l)), acc[q]);
            }
        }
    }
    for (a, out) in acc.iter().zip(y.get_mut(n..).unwrap_or_default().chunks_exact_mut(l)) {
        a.copy_to_slice(out);
    }
}
