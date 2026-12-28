//! Non-uniformly partitioned overlap-save convolution.

use thermite::math::policy::Policy;
use thermite::prelude::*;

use super::FftBackend;
use super::segment::Segment;
use crate::node::BlockSliceNode;

/// Most segments a [`Partitioning`] holds.
pub const MAX_SEGMENTS: usize = 16;

/// How a [`Nupols`] cuts a response: consecutive segments of `parts` partitions of
/// `size` taps each, the first starting at tap 0.
///
/// Segment `j` starts at tap `o_j` (the sum of the earlier segments' spans) and must
/// satisfy `o_j >= size_j - block`: a segment computes its outputs when its last input
/// block arrives, so its earliest output answers an input `size_j - block` samples old.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Partitioning {
    block: usize,
    sizes: [usize; MAX_SEGMENTS],
    parts: [usize; MAX_SEGMENTS],
    count: usize,
}

/// FFT cost for [`Partitioning::optimal`]: a length-`N` transform costs
/// `fft_num / fft_den` times `N log2 N` FMA-equivalents, against 4 per bin and partition
/// for the multiply-accumulate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CostModel {
    /// Numerator of the FFT cost per `N log2 N`.
    pub fft_num: u64,
    /// Denominator of the FFT cost per `N log2 N`, nonzero.
    pub fft_den: u64,
}

#[thermite::no_panic_all]
impl Default for CostModel {
    /// 4 per `N log2 N`: an estimate for a vectorized real FFT against the AVX2
    /// multiply-accumulate, not a measurement.
    #[inline(always)]
    fn default() -> Self {
        Self { fft_num: 4, fft_den: 1 }
    }
}

#[thermite::no_panic_all]
impl Partitioning {
    /// Segments `(size, parts)` in order over base block `block`.
    ///
    /// # Panics
    ///
    /// If `block` is zero, there are no or more than [`MAX_SEGMENTS`] segments, a size
    /// is not a nonzero multiple of `block`, a segment has no partitions, or a segment
    /// starts before `size - block`.
    #[may_panic]
    pub fn new(block: usize, segments: &[(usize, usize)]) -> Self {
        assert!(block > 0, "block must be nonzero");
        assert!(
            !segments.is_empty() && segments.len() <= MAX_SEGMENTS,
            "1 ..= MAX_SEGMENTS segments"
        );
        let mut plan = Self {
            block,
            sizes: [0; MAX_SEGMENTS],
            parts: [0; MAX_SEGMENTS],
            count: segments.len(),
        };
        let mut offset = 0;
        for (j, &(size, parts)) in segments.iter().enumerate() {
            assert!(
                size > 0 && size.is_multiple_of(block),
                "segment sizes must be multiples of the block"
            );
            assert!(parts > 0, "segments need at least one partition");
            assert!(offset + block >= size, "segment {j} starts before size - block");
            plan.sizes[j] = size;
            plan.parts[j] = parts;
            offset += size * parts;
        }
        plan
    }

    /// One segment of `ceil(len / block)` partitions of `block`: [`Upols`](super::Upols).
    // Asserts through `new`.
    #[may_panic]
    pub fn uniform(block: usize, len: usize) -> Self {
        Self::new(block, &[(block, len.div_ceil(block).max(1))])
    }

    /// Sizes doubling from `block`, `per_size` partitions each (W. G. Gardner, "Efficient
    /// convolution without input-output delay", JAES 43(3), 1995), until the next size
    /// would exceed `max_size` or the segment limit. The last segment takes the rest of
    /// `len`. `per_size = 1` starts every size at its earliest legal tap.
    ///
    /// # Panics
    ///
    /// If `block` or `per_size` is zero, or `max_size < block`.
    #[may_panic]
    pub fn gardner(block: usize, len: usize, per_size: usize, max_size: usize) -> Self {
        assert!(
            block > 0 && per_size > 0 && max_size >= block,
            "block, per_size nonzero and max_size >= block"
        );
        let mut segs = [(0, 0); MAX_SEGMENTS];
        let (mut n_segs, mut offset, mut size) = (0, 0, block);
        loop {
            let rest = len.saturating_sub(offset).div_ceil(size).max(1);
            if 2 * size > max_size || n_segs + 1 == MAX_SEGMENTS || rest <= per_size {
                segs[n_segs] = (size, rest);
                n_segs += 1;
                break;
            }
            segs[n_segs] = (size, per_size);
            n_segs += 1;
            offset += per_size * size;
            size *= 2;
        }
        Self::new(block, &segs[..n_segs])
    }

    /// The cheapest plan under `cost` for `outputs` responses of `len` taps, over sizes
    /// `block * 2^k` up to `max_size`, by dynamic programming over (start, smallest
    /// allowed size). A segment costs, per sample, one forward and `outputs` inverse
    /// transforms of `2 size` spread over `size` samples, plus `4 parts (size + 1) /
    /// size` multiply-adds per output (F. Wefers, "Partitioned convolution algorithms for
    /// real-time auralization", 2014, ch. 5). Sizes increase from segment to segment.
    ///
    /// # Panics
    ///
    /// If `block`, `outputs` or `cost.fft_den` is zero, or `max_size < block`.
    #[cfg(feature = "alloc")]
    #[may_panic]
    pub fn optimal(block: usize, len: usize, outputs: usize, max_size: usize, cost: CostModel) -> Self {
        assert!(
            block > 0 && outputs > 0 && cost.fft_den > 0 && max_size >= block,
            "bad optimal() arguments"
        );
        let mut k_n = 0;
        while k_n < MAX_SEGMENTS && block << k_n <= max_size {
            k_n += 1;
        }
        let top = block << (k_n - 1);
        let l_n = len.div_ceil(block).max(1);
        let (c, top) = (outputs as u128, top as u128);
        // Costs per sample scaled by `top * fft_den`, so every term is an integer.
        let seg_cost = |k: usize, n: usize| -> u128 {
            let p = (block << k) as u128;
            let fft = 2 * p * (2 * p).ilog2() as u128;
            let scale = top / p;
            (1 + c) * cost.fft_num as u128 * fft * scale + c * 4 * n as u128 * (p + 1) * scale * cost.fft_den as u128
        };
        // f[o][k]: cheapest cover of blocks [o, l_n) by segments of size index >= k.
        let w = k_n + 1;
        let mut f = alloc::vec![u128::MAX; (l_n + 1) * w];
        let mut pick = alloc::vec![0usize; (l_n + 1) * w];
        for k in 0..w {
            f[l_n * w + k] = 0;
        }
        for o in (0..l_n).rev() {
            for k in (0..k_n).rev() {
                let (mut best, mut n_best) = (f[o * w + k + 1], 0);
                let step = 1usize << k;
                if o + 1 >= step {
                    let mut n = 1;
                    loop {
                        let end = (o + n * step).min(l_n);
                        let tail = f[end * w + k + 1];
                        if tail != u128::MAX {
                            let total = seg_cost(k, n) + tail;
                            if total < best {
                                (best, n_best) = (total, n);
                            }
                        }
                        if end == l_n {
                            break;
                        }
                        n += 1;
                    }
                }
                f[o * w + k] = best;
                pick[o * w + k] = n_best;
            }
        }
        let mut segs = [(0, 0); MAX_SEGMENTS];
        let (mut n_segs, mut o, mut k) = (0, 0, 0);
        while o < l_n {
            let n = pick[o * w + k];
            if n > 0 {
                segs[n_segs] = (block << k, n);
                n_segs += 1;
                o += n << k;
            }
            k += 1;
        }
        Self::new(block, &segs[..n_segs])
    }

    /// The base block.
    #[inline(always)]
    pub fn block(&self) -> usize {
        self.block
    }

    /// Number of segments.
    #[inline(always)]
    pub fn count(&self) -> usize {
        self.count
    }

    /// Segment `j` as `(first tap, size, parts)`.
    ///
    /// # Panics
    ///
    /// If `j >= count()`.
    #[inline(always)]
    #[may_panic]
    pub fn segment(&self, j: usize) -> (usize, usize, usize) {
        assert!(j < self.count, "segment out of range");
        let offset = (0..j).map(|i| self.sizes[i] * self.parts[i]).sum();
        (offset, self.sizes[j], self.parts[j])
    }

    /// Taps covered: the response length this plan holds.
    #[inline(always)]
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.sizes.iter().zip(&self.parts).take(self.count).map(|(s, p)| s * p).sum()
    }
}

struct Stage<V, F> {
    seg: Segment<V, F>,
    /// First tap.
    offset: usize,
    /// Input delay `offset + block - size`: the segment transforms the window ending this
    /// many samples ago, so its outputs land on the current block.
    delay: usize,
    /// Start of the segment's region in the buffer.
    base: usize,
}

/// Non-uniformly partitioned overlap-save convolution (Wefers 2014, ch. 5; Gardner
/// 1995): one input, `outputs` responses, base block `B`, cut by a [`Partitioning`].
///
/// Early taps sit in small partitions, so the first output still answers the current
/// block. Later taps sit in large ones, whose transforms are rare and whose delay lines
/// are short, so cost per sample grows with the logarithm of the response length rather
/// than linearly as in [`Upols`](super::Upols). Each segment is a uniformly partitioned
/// stage that fires when its last input block arrives and adds its outputs into an
/// accumulator ahead of the stream. That work lands in one block, so CPU time per block
/// is uneven (a spike when the largest segment fires). Called with whole blocks it adds
/// no latency.
///
/// Spectra live in the buffer and survive [`reset`](BlockSliceNode::reset).
pub struct Nupols<V, F> {
    stages: [Option<Stage<V, F>>; MAX_SEGMENTS],
    plan: Partitioning,
    outputs: usize,
    /// Input history length, a power of two.
    hist: usize,
    /// Accumulator length per output: the largest segment size.
    acc: usize,
    /// Samples received.
    t: u64,
    /// Accumulator position of the current block.
    pos: usize,
}

impl<V: FloatVector, F: FftBackend<V::Element>> Nupols<V, F> {
    /// A convolver cut by `plan`, with `outputs` responses. `fft(n)` makes a length-`n`
    /// transform (called once per segment with `2 size`).
    ///
    /// # Panics
    ///
    /// If `outputs` is zero or the block is not a whole number of vectors.
    // RULE ZERO: construction only; layout arithmetic, names `V` for its lane count.
    pub fn new(plan: &Partitioning, outputs: usize, mut fft: impl FnMut(usize) -> F) -> Self {
        let b = plan.block;
        assert!(outputs > 0, "outputs must be nonzero");
        assert!(
            b.is_multiple_of(V::LANES),
            "the block must be a whole number of vectors"
        );
        let mut span = 0;
        let mut acc = 0;
        for j in 0..plan.count {
            let (offset, size, _) = plan.segment(j);
            span = span.max(offset + b - size + 2 * size);
            acc = acc.max(size);
        }
        let hist = span.next_power_of_two();
        let mut base = hist + outputs * acc;
        let mut stages = [const { None }; MAX_SEGMENTS];
        for (j, stage) in stages[..plan.count].iter_mut().enumerate() {
            let (offset, size, parts) = plan.segment(j);
            let seg = Segment::new(fft(2 * size), size, parts, 1, outputs);
            let len = seg.buffer_len();
            *stage = Some(Stage {
                seg,
                offset,
                delay: offset + b - size,
                base,
            });
            base += len;
        }
        Self {
            stages,
            plan: *plan,
            outputs,
            hist,
            acc,
            t: 0,
            pos: 0,
        }
    }

    /// The partitioning.
    #[inline(always)]
    pub fn plan(&self) -> &Partitioning {
        &self.plan
    }

    /// Loads output `output`'s response `ir` (at most `plan().len()` taps).
    ///
    /// # Panics
    ///
    /// If `output` is out of range or `ir` is too long.
    // RULE ZERO: element copies and segment FFT calls; no `V` arithmetic.
    pub fn set_ir(&mut self, buf: &mut [V::Element], output: usize, ir: &[V::Element]) {
        assert!(output < self.outputs, "output out of range");
        assert!(
            ir.len() <= self.plan.len(),
            "impulse response longer than the convolver"
        );
        for st in self.stages.iter_mut().flatten() {
            let size = st.seg.size();
            let sbuf = &mut buf[st.base..][..st.seg.buffer_len()];
            for p in 0..st.seg.parts() {
                let time = st.seg.staging(sbuf);
                time.fill(V::Element::ZERO);
                let start = (st.offset + p * size).min(ir.len());
                let taps = &ir[start..(start + size).min(ir.len())];
                time[..taps.len()].copy_from_slice(taps);
                st.seg.load_staged(sbuf, output, 0, p);
            }
        }
    }

    /// Loads every output's response from time-major frames `[T][outputs]` (`T` at most
    /// `plan().len()`).
    ///
    /// # Panics
    ///
    /// If `frames` is not whole frames or is too long.
    // RULE ZERO: element copies and segment FFT calls; no `V` arithmetic.
    pub fn set_ir_frames(&mut self, buf: &mut [V::Element], frames: &[V::Element]) {
        let c_n = self.outputs;
        let len = frames.len() / c_n;
        assert_eq!(frames.len(), len * c_n, "frames are not whole");
        assert!(len <= self.plan.len(), "impulse response longer than the convolver");
        for st in self.stages.iter_mut().flatten() {
            let size = st.seg.size();
            let sbuf = &mut buf[st.base..][..st.seg.buffer_len()];
            for c in 0..c_n {
                for p in 0..st.seg.parts() {
                    let time = st.seg.staging(sbuf);
                    time.fill(V::Element::ZERO);
                    let start = (st.offset + p * size).min(len);
                    let end = (start + size).min(len);
                    for t in start..end {
                        time[t - start] = frames[t * c_n + c];
                    }
                    st.seg.load_staged(sbuf, c, 0, p);
                }
            }
        }
    }
}

impl<V: FloatVector, F: FftBackend<V::Element>> BlockSliceNode<V> for Nupols<V, F> {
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
        self.plan.block
    }

    #[inline(always)]
    fn buffer_len(&self) -> usize {
        let segs: usize = self.stages.iter().flatten().map(|st| st.seg.buffer_len()).sum();
        self.hist + self.outputs * self.acc + segs
    }

    // RULE ZERO: per-block driver; ring copies, segment FFT calls and the dispatched
    // `accumulate`, no `V` arithmetic of its own.
    fn process_p<P: Policy>(&mut self, buf: &mut [V::Element], input: &[V::Element], output: &mut [V::Element]) {
        let (b, c_n, h_n, a_n) = (self.plan.block, self.outputs, self.hist, self.acc);
        assert_eq!(input.len(), b, "input must be one block");
        assert_eq!(output.len(), b * c_n, "output must be one block of frames");
        assert!(
            buf.len() >= self.buffer_len(),
            "buffer shorter than the convolver needs"
        );
        let (hist, rest) = buf.split_at_mut(h_n);
        let (acc, segs) = rest.split_at_mut(c_n * a_n);
        let base = h_n + c_n * a_n;

        ring_write(hist, (self.t % h_n as u64) as usize, input);
        self.t += b as u64;
        for st in self.stages.iter_mut().flatten() {
            let (size, delay) = (st.seg.size() as u64, st.delay as u64);
            if self.t < delay || !(self.t - delay).is_multiple_of(size) {
                continue;
            }
            let sbuf = &mut segs[st.base - base..][..st.seg.buffer_len()];
            // Window of `2 size` inputs ending `delay` samples ago. Samples before the
            // stream started read as the history's untouched zeros.
            let start = (self.t.wrapping_sub(delay + 2 * size) % h_n as u64) as usize;
            ring_read(hist, start, st.seg.staging(sbuf));
            st.seg.push_staged(sbuf, 0);
            for c in 0..c_n {
                let valid = st.seg.output(sbuf, c);
                let ring = &mut acc[c * a_n..][..a_n];
                let first = (a_n - self.pos).min(valid.len());
                accumulate::<V>(&mut ring[self.pos..self.pos + first], &valid[..first]);
                accumulate::<V>(&mut ring[..valid.len() - first], &valid[first..]);
            }
            st.seg.advance();
        }
        for c in 0..c_n {
            let cur = &mut acc[c * a_n + self.pos..][..b];
            for t in 0..b {
                output[t * c_n + c] = cur[t];
            }
            cur.fill(V::Element::ZERO);
        }
        self.pos = if self.pos + b == a_n { 0 } else { self.pos + b };
    }

    // RULE ZERO: element fills and segment resets; no `V` arithmetic.
    fn reset(&mut self, buf: &mut [V::Element]) {
        let head = self.hist + self.outputs * self.acc;
        buf[..head].fill(V::Element::ZERO);
        for st in self.stages.iter_mut().flatten() {
            let len = st.seg.buffer_len();
            st.seg.reset(&mut buf[st.base..][..len]);
        }
        self.t = 0;
        self.pos = 0;
    }
}

/// Writes `x` into `ring` from `at`, wrapping.
#[inline(always)]
#[thermite::no_panic]
fn ring_write<E: Copy>(ring: &mut [E], at: usize, x: &[E]) {
    let (head, tail) = ring.split_at_mut(at.min(ring.len()));
    let first = tail.len().min(x.len());
    let (xa, xb) = x.split_at(first);
    tail[..first].copy_from_slice(xa);
    let n = xb.len().min(head.len());
    head[..n].copy_from_slice(&xb[..n]);
}

/// Fills `out` from `ring` starting at `at`, wrapping.
#[inline(always)]
#[thermite::no_panic]
fn ring_read<E: Copy>(ring: &[E], at: usize, out: &mut [E]) {
    let (head, tail) = ring.split_at(at.min(ring.len()));
    let first = tail.len().min(out.len());
    let (oa, ob) = out.split_at_mut(first);
    oa.copy_from_slice(&tail[..first]);
    let n = ob.len().min(head.len());
    ob[..n].copy_from_slice(&head[..n]);
}

/// `dst += src` over whole vectors (both lengths a multiple of the lane count).
#[thermite::dispatch(V, outline)]
fn accumulate<V: FloatVector>(dst: &mut [V::Element], src: &[V::Element]) {
    let l = V::LANES;
    let n = dst.len();
    assert!(src.len() == n && n.is_multiple_of(l), "whole vectors of equal length");
    for j in (0..n).step_by(l) {
        // SAFETY: `j + l <= n` and both slices hold `n` elements.
        unsafe {
            let d = dst.as_mut_ptr().add(j);
            (V::load_unaligned(d) + V::load_unaligned(src.as_ptr().add(j))).store_unaligned(d);
        }
    }
}
