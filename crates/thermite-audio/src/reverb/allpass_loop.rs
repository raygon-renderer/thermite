//! Allpass-loop stereo reverb.
//!
//! Lanes are independent reverb instances that share delay lengths, so every delay
//! read is one contiguous row load from a caller's slice.
//!
//! A single instance (1-lane vectors) also runs with time in lanes through
//! [`AllpassLoop::process_stream`]: a vector holds `W::LANES` consecutive samples of the
//! one stream. Every delay in the loop is at least that long, so a block's delay reads
//! only see samples written before the block, and the 68 allpasses and 8 block delays
//! are plain vector arithmetic in `tick`'s order of operations. The loop filters are
//! arbitrary per-lane nodes, so they tick sample by sample over the block's lanes.

use thermite::const_splat;
use thermite::generic_array::GenericArray;
use thermite::generic_array::typenum::U1;
use thermite::math::TranscendentalMath;
use thermite::math::policy::Policy;
use thermite::prelude::*;

use super::{Ring, scale_44k1};
use crate::stream::{last_lane, load_n, shift_in, store_n};
use thermite_dsp::math::flush;
use thermite_dsp::node::Node;

/// Left-channel Schroeder allpass delays at 44.1 kHz (`reverb.rs:163-166`).
pub const ALLPASS_LOOP_LEFT: [usize; 32] = [
    401, 421, 443, 463, 487, 503, 523, 547, 563, 587, 607, 619, 643, 661, 683, 701, 727, 743, 761, 787, 809, 823, 839,
    863, 883, 907, 929, 947, 967, 983, 1009, 1021,
];
/// Right-channel Schroeder allpass delays at 44.1 kHz (`reverb.rs:167-170`).
pub const ALLPASS_LOOP_RIGHT: [usize; 32] = [
    419, 433, 457, 479, 491, 509, 541, 557, 577, 593, 613, 631, 653, 673, 691, 719, 733, 757, 773, 797, 811, 829, 853,
    877, 887, 911, 937, 953, 977, 997, 1013, 1033,
];
/// Block delays at 44.1 kHz. Block `i` uses entry `7 - i`.
pub const ALLPASS_LOOP_BLOCKS: [usize; 8] = [1087, 1091, 1093, 1097, 1103, 1109, 1117, 1123];
/// Input allpass delays at 44.1 kHz: two on the left input, two on
/// the right.
pub const ALLPASS_LOOP_PRE: [usize; 4] = [245, 367, 263, 349];

/// A Schroeder allpass nested around a `D - 1` sample delay: `z` is `v` from `D`
/// ticks ago, `v = x - c z`, `y = c v + z`.
#[derive(Debug, Clone, Copy)]
struct Allpass {
    ring: Ring,
}

impl Allpass {
    /// One sample at tick `t` with coefficient `c`.
    ///
    /// # Safety
    ///
    /// `buf` must hold the ring.
    #[inline(always)]
    unsafe fn step<V: FloatVector, P: Policy>(&self, buf: &mut [V::Element], t: usize, c: V, x: V) -> V {
        let z: V = unsafe { self.ring.load(buf, t) };
        let v = flush::<V, P>(c.nmul_adde(z, x));
        unsafe { self.ring.store(buf, t, v) };
        c.mul_adde(v, z)
    }

    /// Ticks `t..t + n` of one stream with time in lanes.
    ///
    /// # Safety
    ///
    /// `buf` must hold the ring, at least `W::LANES` long, and `1 <= n <= W::LANES`.
    #[inline(always)]
    unsafe fn step_lanes<W: FloatVector, P: Policy>(&self, buf: &mut [W::Element], t: usize, c: W, x: W, n: usize) -> W {
        let z: W = unsafe { self.ring.load_stream(buf, t) };
        let v = flush::<W, P>(c.nmul_adde(z, x));
        unsafe { self.ring.store_stream(buf, t, v, n) };
        c.mul_adde(v, z)
    }
}

/// Lanes `0..n` of `v` through the 1-lane node `f`, in time order. The other lanes pass.
#[inline(always)]
fn tick_lanes<V: FloatVector<Lanes = U1>, W: FloatVector<Element = V::Element>, F: Node<V>, P: Policy>(
    f: &mut F,
    v: W,
    n: usize,
) -> W {
    let mut a: GenericArray<W::Element, W::Lanes> = GenericArray::default();
    v.copy_to_slice(&mut a);
    for j in 0..n {
        a[j] = f.tick_p::<P>(V::splat(a[j])).extractv(0);
    }
    W::from_slice(&a)
}

/// One of the eight blocks of the loop: a delay, four allpasses on the left input, the
/// left filter, four on the right, the right filter.
#[derive(Debug, Clone, Copy)]
struct Block<F> {
    delay: Ring,
    left: [Allpass; 4],
    right: [Allpass; 4],
    filter: [F; 2],
}

/// Allpass-loop stereo reverb: stereo input through two input
/// allpasses per side (on half the input), then a single loop of 8 blocks, each
///
/// ```text
/// v = delay(v)
/// v = AP(a v + in_L) -> 3 more AP -> filter      (left output: the last block's v)
/// v = AP(a v + in_R) -> 3 more AP -> filter      (right output: the last block's v)
/// ```
///
/// with the last block's `v` fed back to the first on the next sample. 68 Schroeder
/// allpasses with prime delays (401...1033 samples at 44.1 kHz), allpass coefficient
/// `lerp(0.5, 0.9, diffusion)`, loop gain `a = 10^(-3 * 0.035 / time)` per block. The
/// 16 `filter` copies are any per-lane [`Node`] (an 8 kHz one-pole lowpass is a good
/// start). They run inside the loop, so they shape the decay.
///
/// Delays are the 44.1 kHz sample counts scaled to the sample rate and rounded.
#[derive(Debug, Clone)]
pub struct AllpassLoop<V, F> {
    pre: [Allpass; 4],
    blocks: [Block<F>; 8],
    coeff: V,
    a: V,
    feedback: V,
    rows: usize,
    t: usize,
}

impl<V: TranscendentalMath, F: Node<V> + Clone> AllpassLoop<V, F> {
    /// The reverb at `sample_rate` with a 60 dB decay `time` (seconds), `diffusion` in
    /// 0...1, and a copy of `filter` at each of the 16 filter points.
    #[inline(always)]
    pub fn new(sample_rate: u32, time: V, diffusion: V, filter: F) -> Self {
        let mut base = 0;
        let mut ring = |len: usize| {
            let r = Ring::new(base, len);
            base += r.rows;
            r
        };
        // An allpass around a `(d - 1) / 44100 s` delay, one more sample held.
        let mut allpass = |d: usize| Allpass {
            ring: ring(scale_44k1(d - 1, sample_rate) + 1),
        };
        let pre = ALLPASS_LOOP_PRE.map(&mut allpass);
        let blocks: [Block<F>; 8] = core::array::from_fn(|i| Block {
            left: core::array::from_fn(|j| allpass(ALLPASS_LOOP_LEFT[i + j * 8])),
            right: core::array::from_fn(|j| allpass(ALLPASS_LOOP_RIGHT[i + j * 8])),
            delay: Ring {
                base: 0,
                len: 0,
                rows: 0,
            },
            filter: [filter.clone(), filter.clone()],
        });
        let mut blocks = blocks;
        for (i, b) in blocks.iter_mut().enumerate() {
            b.delay = ring(scale_44k1(ALLPASS_LOOP_BLOCKS[7 - i], sample_rate));
        }
        let lo: V = const_splat!(ratio <V::Element>: 1 / 2);
        let hi: V = const_splat!(ratio <V::Element>: 9 / 10);
        let per: V = const_splat!(ratio <V::Element>: -105 / 1000);
        Self {
            pre,
            blocks,
            coeff: diffusion.mix(lo, hi),
            a: (per * V::LN_10 / time).exp(),
            feedback: V::ZERO,
            rows: base,
            t: 0,
        }
    }
}

impl<V: FloatVector, F: Node<V>> AllpassLoop<V, F> {
    /// Elements of buffer needed.
    #[inline(always)]
    pub fn buffer_len(&self) -> usize {
        self.rows * V::LANES
    }

    /// The per-block loop gain `a`.
    #[inline(always)]
    pub fn loop_gain(&self) -> V {
        self.a
    }

    /// One stereo sample with the reverb's memory in `buf` ([`buffer_len`](Self::buffer_len)
    /// elements, the same buffer every call).
    #[inline(always)]
    pub fn tick_p<P: Policy>(&mut self, buf: &mut [V::Element], l: V, r: V) -> (V, V) {
        // Every ring lies inside rows `0..rows`: one check covers all their accesses.
        assert!(buf.len() >= self.buffer_len(), "buffer shorter than the reverb needs");
        let (t, c, a) = (self.t, self.coeff, self.a);
        // SAFETY (every step): rings are inside rows `0..rows`, asserted above.
        let (in_l, in_r) = unsafe {
            let in_l = self.pre[0].step::<V, P>(buf, t, c, l * V::HALF);
            let in_l = self.pre[1].step::<V, P>(buf, t, c, in_l);
            let in_r = self.pre[2].step::<V, P>(buf, t, c, r * V::HALF);
            let in_r = self.pre[3].step::<V, P>(buf, t, c, in_r);
            (in_l, in_r)
        };
        let (mut v, mut out_l, mut out_r) = (self.feedback, V::ZERO, V::ZERO);
        for block in &mut self.blocks {
            unsafe {
                let delayed: V = block.delay.load(buf, t);
                block.delay.store(buf, t, v);
                v = a.mul_adde(delayed, in_l);
                for ap in &block.left {
                    v = ap.step::<V, P>(buf, t, c, v);
                }
                v = block.filter[0].tick_p::<P>(v);
                out_l = v;
                v = a.mul_adde(v, in_r);
                for ap in &block.right {
                    v = ap.step::<V, P>(buf, t, c, v);
                }
                v = block.filter[1].tick_p::<P>(v);
                out_r = v;
            }
        }
        self.feedback = flush::<V, P>(v);
        self.t = t.wrapping_add(1);
        (out_l, out_r)
    }

    /// [`tick_p`](Self::tick_p) under the default policy.
    #[inline(always)]
    pub fn tick(&mut self, buf: &mut [V::Element], l: V, r: V) -> (V, V) {
        self.tick_p::<crate::policy::DefaultAudioPolicy>(buf, l, r)
    }

    /// Clears the loop state and resets the loop filters ([`Node::reset`]). The caller
    /// zeroes the buffer.
    #[inline(always)]
    pub fn reset(&mut self) {
        for b in &mut self.blocks {
            for f in &mut b.filter {
                f.reset();
            }
        }
        self.feedback = V::ZERO;
        self.t = 0;
    }

    /// The 16 loop filters, `[block][left, right]`.
    #[inline(always)]
    pub fn filters_mut(&mut self) -> impl Iterator<Item = &mut F> {
        self.blocks.iter_mut().flat_map(|b| b.filter.iter_mut())
    }
}

impl<V: FloatVector<Lanes = U1>, F: Node<V>> AllpassLoop<V, F> {
    /// One stereo stream through this single reverb with time in lanes: `l` and `r` in
    /// place (equal lengths, any length), `W::LANES` consecutive samples per vector, the
    /// memory in `buf` (the same buffer as [`tick`](Self::tick)). Calls and ticks may
    /// alternate.
    ///
    /// Every operation is `tick`'s, in the same order, so the result is the same as
    /// ticking sample by sample. The allpasses and delays run `W::LANES` samples at once,
    /// and the 16 loop filters tick their lanes in time order. A reverb with a delay shorter
    /// than `W::LANES` runs sample by sample.
    ///
    /// # Panics
    ///
    /// If `l` and `r` differ in length or `buf` is shorter than
    /// [`buffer_len`](Self::buffer_len).
    #[inline(always)]
    pub fn process_stream_p<W: FloatVector<Element = V::Element>, P: Policy>(
        &mut self,
        buf: &mut [V::Element],
        l: &mut [V::Element],
        r: &mut [V::Element],
    ) {
        allpass_loop_stream::<V, W, F, P>(self, buf, l, r);
    }

    /// [`process_stream_p`](Self::process_stream_p) under the default policy.
    #[inline(always)]
    pub fn process_stream<W: FloatVector<Element = V::Element>>(
        &mut self,
        buf: &mut [V::Element],
        l: &mut [V::Element],
        r: &mut [V::Element],
    ) {
        allpass_loop_stream::<V, W, F, crate::policy::DefaultAudioPolicy>(self, buf, l, r);
    }

    /// The shortest delay, samples.
    #[inline(always)]
    fn shortest(&self) -> usize {
        let mut m = usize::MAX;
        for ap in &self.pre {
            m = m.min(ap.ring.len);
        }
        for b in &self.blocks {
            m = m.min(b.delay.len);
            for ap in b.left.iter().chain(b.right.iter()) {
                m = m.min(ap.ring.len);
            }
        }
        m
    }
}

#[thermite::dispatch(W, outline)]
fn allpass_loop_stream<V: FloatVector<Lanes = U1>, W: FloatVector<Element = V::Element>, F: Node<V>, P: Policy>(
    rv: &mut AllpassLoop<V, F>,
    buf: &mut [V::Element],
    l: &mut [V::Element],
    r: &mut [V::Element],
) {
    assert_eq!(l.len(), r.len(), "left and right differ in length");
    assert!(buf.len() >= rv.rows, "buffer shorter than the reverb needs");
    if rv.shortest() < W::LANES {
        for i in 0..l.len() {
            let (yl, yr) = rv.tick_p::<P>(buf, V::splat(l[i]), V::splat(r[i]));
            (l[i], r[i]) = (yl.extractv(0), yr.extractv(0));
        }
        return;
    }
    let (c, a) = (W::splat(rv.coeff.extractv(0)), W::splat(rv.a.extractv(0)));
    let mut i = 0;
    while i < l.len() {
        let n = W::LANES.min(l.len() - i);
        let t = rv.t;
        // SAFETY (every ring access): rings are inside rows `0..rows` of `buf` (asserted)
        // and at least `W::LANES` long, and `i + n <= l.len() == r.len()`.
        unsafe {
            let xl = load_n::<W>(l.as_ptr().add(i), n);
            let xr = load_n::<W>(r.as_ptr().add(i), n);
            let in_l = rv.pre[0].step_lanes::<W, P>(buf, t, c, xl * W::HALF, n);
            let in_l = rv.pre[1].step_lanes::<W, P>(buf, t, c, in_l, n);
            let in_r = rv.pre[2].step_lanes::<W, P>(buf, t, c, xr * W::HALF, n);
            let in_r = rv.pre[3].step_lanes::<W, P>(buf, t, c, in_r, n);
            // Block 0's delay takes the loop output one tick late: written last, below.
            let first: W = rv.blocks[0].delay.load_stream(buf, t);
            let (mut v, mut out_l, mut out_r) = (W::ZERO, W::ZERO, W::ZERO);
            for (bi, block) in rv.blocks.iter_mut().enumerate() {
                let delayed = if bi == 0 {
                    first
                } else {
                    let d: W = block.delay.load_stream(buf, t);
                    block.delay.store_stream(buf, t, v, n);
                    d
                };
                v = a.mul_adde(delayed, in_l);
                for ap in &block.left {
                    v = ap.step_lanes::<W, P>(buf, t, c, v, n);
                }
                v = tick_lanes::<V, W, F, P>(&mut block.filter[0], v, n);
                out_l = v;
                v = a.mul_adde(v, in_r);
                for ap in &block.right {
                    v = ap.step_lanes::<W, P>(buf, t, c, v, n);
                }
                v = tick_lanes::<V, W, F, P>(&mut block.filter[1], v, n);
                out_r = v;
            }
            let fb = flush::<W, P>(v);
            rv.blocks[0].delay.store_stream(buf, t, shift_in(rv.feedback.extractv(0), fb), n);
            rv.feedback = V::splat(last_lane(fb, n));
            store_n(out_l, l.as_mut_ptr().add(i), n);
            store_n(out_r, r.as_mut_ptr().add(i), n);
        }
        rv.t = t.wrapping_add(n);
        i += n;
    }
}

/// [`AllpassLoop`] with its buffer allocated.
#[cfg(feature = "alloc")]
pub struct OwnedAllpassLoop<V: FloatVector, F> {
    /// The reverb. Its delay memory is the allocated buffer.
    pub reverb: AllpassLoop<V, F>,
    buf: alloc::vec::Vec<V::Element>,
}

#[cfg(feature = "alloc")]
impl<V: FloatVector, F: Node<V>> OwnedAllpassLoop<V, F> {
    /// Allocates a zeroed buffer for `reverb`.
    #[inline(always)]
    pub fn new(reverb: AllpassLoop<V, F>) -> Self {
        let buf = alloc::vec![V::Element::ZERO; reverb.buffer_len()];
        Self { reverb, buf }
    }

    /// One stereo sample: [`AllpassLoop::tick`] in the owned buffer.
    #[inline(always)]
    pub fn tick(&mut self, l: V, r: V) -> (V, V) {
        self.reverb.tick(&mut self.buf, l, r)
    }

    /// Clears the reverb and zeroes its buffer.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.reverb.reset();
        self.buf.fill(V::Element::ZERO);
    }
}

#[cfg(feature = "alloc")]
impl<V: FloatVector<Lanes = U1>, F: Node<V>> OwnedAllpassLoop<V, F> {
    /// One stereo stream with time in lanes: [`AllpassLoop::process_stream`] in the
    /// owned buffer.
    #[inline(always)]
    pub fn process_stream<W: FloatVector<Element = V::Element>>(&mut self, l: &mut [V::Element], r: &mut [V::Element]) {
        self.reverb.process_stream::<W>(&mut self.buf, l, r);
    }
}
