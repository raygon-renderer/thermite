//! Schroeder-style reverberators: parallel lowpass combs into series allpasses. M. R.
//! Schroeder, "Natural sounding artificial reverberation", JAES 10(3), 1962, and J. A.
//! Moorer, "About this reverberation business", CMJ 3(2), 1979 (comb delays and
//! gains from its Table 2).
//!
//! Lanes are independent reverb instances that share delay lengths, so every delay
//! read is one contiguous row load from a caller's slice ([`SliceNode`]).
//!
//! A single instance (1-lane vectors) also runs with time in lanes through
//! `process_stream`: a vector holds `W::LANES` consecutive samples of the one stream.
//! Every delay is at least that long, so a block's delay reads only see samples written
//! before the block, and the delays need no recurrence across the lanes. The comb's
//! damping one-pole does: it runs as a first-order linear recurrence scan
//! ([`AffineScan`], the parallel prefix of W. D. Hillis and G. L. Steele, "Data
//! parallel algorithms", CACM 29(12), 1986, and G. E. Blelloch, "Prefix sums and their
//! applications", CMU-CS-90-190, 1990). The buffer layout and the state are the same as
//! `tick`'s, so the two can alternate on one instance.

use thermite::const_splat;
use thermite::generic_array::typenum::U1;
use thermite::math::TranscendentalMath;
use thermite::math::policy::Policy;
use thermite::prelude::*;

use super::{Ring, loop_gain, nearest_prime};
use crate::stream::{last_lane, load_n, store_n};
use thermite_dsp::math::flush;
use thermite_dsp::node::SliceNode;
use thermite_dsp::scan::AffineScan;

/// Lowpass-feedback comb (Moorer's Fig. 5): the delayed sample goes
/// through `store = (1 - damp) out + damp store` and back as `store * feedback`. Its
/// loop filter is `feedback (1 - damp) / (1 - damp z^-1)`, Moorer's `g2 / (1 - g1
/// z^-1)` with `g1 = damp`, `g2 = feedback (1 - damp)`, stable for `feedback < 1`.
#[derive(Debug, Clone, Copy)]
pub struct LowpassComb<V> {
    pub(super) ring: Ring,
    pub(super) store: V,
    /// Loop gain per lane, below 1.
    pub feedback: V,
    /// Loop lowpass coefficient per lane, 0 (no damping) to below 1.
    pub damp: V,
    /// Sample counter when the comb runs alone. Inside a reverb the reverb's counter
    /// drives every ring.
    t: usize,
}

#[thermite::no_panic_all]
impl<V: FloatVector> LowpassComb<V> {
    /// A comb of `len` samples.
    #[inline(always)]
    pub fn new(len: usize, feedback: V, damp: V) -> Self {
        Self::with_ring(Ring::new(0, len), feedback, damp)
    }

    #[inline(always)]
    pub(super) fn with_ring(ring: Ring, feedback: V, damp: V) -> Self {
        Self {
            ring,
            store: V::ZERO,
            feedback,
            damp,
            t: 0,
        }
    }

    /// One sample at tick `t`.
    ///
    /// # Safety
    ///
    /// `buf` must hold the ring: `(ring.base + ring.rows) * LANES` elements.
    #[inline(always)]
    pub(super) unsafe fn step<P: Policy>(&mut self, buf: &mut [V::Element], t: usize, x: V) -> V {
        let out = unsafe { self.ring.load::<V>(buf, t) };
        self.store = flush::<V, P>(out.mul_adde(V::ONE - self.damp, self.store * self.damp));
        unsafe { self.ring.store(buf, t, self.feedback.mul_adde(self.store, x)) };
        out
    }
}

/// A comb's constants for one stream with time in lanes, built once per call.
#[derive(Debug, Clone)]
pub(super) struct CombLanes<W: FloatVector> {
    /// `$s_t = (1 - c) s_{t-1} + c\, y_t$` in delta form (`$a - 1 = -c$`).
    scan: AffineScan<W>,
    /// `$c = 1 - $` damp, rounded as the sample-at-a-time update rounds it.
    c: W,
    feedback: W,
}

#[thermite::no_panic_all]
impl<V: FloatVector<Lanes = U1>> LowpassComb<V> {
    /// The comb's constants with time in lanes.
    #[inline(always)]
    pub(super) fn lanes<W: FloatVector<Element = V::Element>>(&self) -> CombLanes<W> {
        let c = (V::ONE - self.damp).extractv(0);
        CombLanes {
            scan: AffineScan::new(-c),
            c: W::splat(c),
            feedback: W::splat(self.feedback.extractv(0)),
        }
    }

    /// [`lanes`](Self::lanes), copying `like`'s scan when the damping matches.
    #[inline(always)]
    pub(super) fn lanes_like<W: FloatVector<Element = V::Element>>(&self, like: &CombLanes<W>) -> CombLanes<W> {
        let c = (V::ONE - self.damp).extractv(0);
        if c == like.c.extractv(0) {
            CombLanes {
                scan: like.scan.clone(),
                c: like.c,
                feedback: W::splat(self.feedback.extractv(0)),
            }
        } else {
            self.lanes()
        }
    }

    /// Ticks `t..t + n` (`n <= W::LANES`, at least 1) with time in lanes. Lanes from `n`
    /// up are don't-cares.
    ///
    /// # Safety
    ///
    /// `buf` must hold the ring, and the ring must be at least `W::LANES` long.
    #[inline(always)]
    pub(super) unsafe fn step_lanes<W: FloatVector<Element = V::Element>, P: Policy>(
        &mut self,
        k: &CombLanes<W>,
        buf: &mut [V::Element],
        t: usize,
        x: W,
        n: usize,
    ) -> W {
        let out: W = unsafe { self.ring.load_stream(buf, t) };
        let s = flush::<W, P>(k.scan.scan(out * k.c, self.store.extractv(0)));
        self.store = V::splat(last_lane(s, n));
        unsafe { self.ring.store_stream(buf, t, k.feedback.mul_adde(s, x), n) };
        out
    }

    /// One stream through this single comb with time in lanes: `io` in place, any
    /// length, `W::LANES` consecutive samples per vector, the comb's memory in `buf` (the
    /// same buffer as [`tick_p`](SliceNode::tick_p)). Calls and ticks may alternate.
    ///
    /// The delay reads and writes are whole vectors, and the damping one-pole is an
    /// [`AffineScan`]. With `damp = 0` the scan is exact and the result equals ticking
    /// sample by sample. Otherwise it agrees up to rounding. A comb shorter than
    /// `W::LANES` runs sample by sample.
    ///
    /// # Panics
    ///
    /// If `buf` is shorter than [`buffer_len`](SliceNode::buffer_len).
    /// [`process_stream_unchecked_p`](Self::process_stream_unchecked_p) is the form with
    /// no panic.
    #[inline(always)]
    #[may_panic]
    pub fn process_stream_p<W: FloatVector<Element = V::Element>, P: Policy>(
        &mut self,
        buf: &mut [V::Element],
        io: &mut [V::Element],
    ) {
        assert!(buf.len() >= SliceNode::<V>::buffer_len(self), "buffer shorter than the comb needs");
        // SAFETY: just checked.
        unsafe { self.process_stream_unchecked_p::<W, P>(buf, io) }
    }

    /// [`process_stream_p`](Self::process_stream_p) with no bounds checks on `buf`:
    /// nothing in it can panic.
    ///
    /// # Safety
    ///
    /// `buf` holds at least [`buffer_len`](SliceNode::buffer_len) elements.
    #[inline(always)]
    pub unsafe fn process_stream_unchecked_p<W: FloatVector<Element = V::Element>, P: Policy>(
        &mut self,
        buf: &mut [V::Element],
        io: &mut [V::Element],
    ) {
        // SAFETY: the caller's contract is `comb_stream`'s.
        unsafe { comb_stream::<V, W, P>(self, buf, io) }
    }

    /// [`process_stream_p`](Self::process_stream_p) under the default policy.
    ///
    /// # Panics
    ///
    /// As [`process_stream_p`](Self::process_stream_p).
    #[inline(always)]
    #[may_panic]
    pub fn process_stream<W: FloatVector<Element = V::Element>>(&mut self, buf: &mut [V::Element], io: &mut [V::Element]) {
        self.process_stream_p::<W, crate::policy::DefaultAudioPolicy>(buf, io);
    }
}

/// # Safety
///
/// `buf` holds at least [`buffer_len`](SliceNode::buffer_len) elements.
#[thermite::dispatch(W, outline)]
unsafe fn comb_stream<V: FloatVector<Lanes = U1>, W: FloatVector<Element = V::Element>, P: Policy>(
    c: &mut LowpassComb<V>,
    buf: &mut [V::Element],
    io: &mut [V::Element],
) {
    if c.ring.len() < W::LANES {
        for e in io.iter_mut() {
            // SAFETY: the caller's contract is `tick_unchecked_p`'s.
            *e = unsafe { c.tick_unchecked_p::<P>(buf, V::splat(*e)) }.extractv(0);
        }
        return;
    }
    let k = c.lanes::<W>();
    let mut i = 0;
    while i < io.len() {
        let n = W::LANES.min(io.len() - i);
        // SAFETY: `i + n <= io.len()`, and the ring is inside `buf` (the caller's contract)
        // and at least `W::LANES` long.
        unsafe {
            let x = load_n::<W>(io.as_ptr().add(i), n);
            let y = c.step_lanes::<W, P>(&k, buf, c.t, x, n);
            store_n(y, io.as_mut_ptr().add(i), n);
        }
        c.t = c.t.wrapping_add(n);
        i += n;
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> SliceNode<V> for LowpassComb<V> {
    const LATENCY: usize = 8;
    const FMA_OPS: usize = 4;

    #[inline(always)]
    fn buffer_len(&self) -> usize {
        self.ring.end().saturating_mul(V::LANES)
    }

    #[inline(always)]
    #[may_panic]
    fn tick_p<P: Policy>(&mut self, buf: &mut [V::Element], x: V) -> V {
        assert!(buf.len() >= self.buffer_len(), "buffer shorter than the comb needs");
        // SAFETY: just checked.
        unsafe { self.tick_unchecked_p::<P>(buf, x) }
    }

    #[inline(always)]
    unsafe fn tick_unchecked_p<P: Policy>(&mut self, buf: &mut [V::Element], x: V) -> V {
        // SAFETY: the ring is inside `buffer_len`, per this function's contract.
        let y = unsafe { self.step::<P>(buf, self.t, x) };
        self.t = self.t.wrapping_add(1);
        y
    }

    #[inline(always)]
    #[may_panic]
    fn reset(&mut self, buf: &mut [V::Element]) {
        buf[self.ring.base() * V::LANES..SliceNode::<V>::buffer_len(self)].fill(V::Element::ZERO);
        self.t = 0;
        self.store = V::ZERO;
    }
}

/// Schroeder's reverberator: `C` parallel combs (feedback from [`loop_gain`], so every
/// comb decays in `t60`), summed, then `A` series allpasses ([`thermite_dsp::delay::AllNest`]
/// form: `v = x - g z`, `y = g v + z`). Schroeder suggests four combs between 30 and 45
/// ms and two allpasses near 5 and 1.7 ms with gain 0.7. Evenly spaced comb delays
/// bunch their echoes, so prefer mutually prime lengths.
#[derive(Debug, Clone, Copy)]
pub struct Schroeder<V, const C: usize, const A: usize> {
    combs: [LowpassComb<V>; C],
    /// Each allpass's ring and gain.
    allpasses: [(Ring, V); A],
    rows: usize,
    /// Sample counter driving every ring.
    t: usize,
}

#[thermite::no_panic_all]
impl<V: TranscendentalMath, const C: usize, const A: usize> Schroeder<V, C, A> {
    /// Combs of `comb_lengths` samples decaying in `t60` seconds, allpasses of
    /// `allpass_lengths` samples with gains `allpass_gains`.
    #[inline(always)]
    pub fn new(
        sample_rate: V,
        t60: V,
        comb_lengths: [usize; C],
        allpass_lengths: [usize; A],
        allpass_gains: [V; A],
    ) -> Self {
        let mut base = 0;
        let mut combs = [LowpassComb::new(1, V::ZERO, V::ZERO); C];
        for k in 0..C {
            let len = comb_lengths[k];
            let ring = Ring::new(base, len);
            base = ring.end();
            combs[k] = LowpassComb::with_ring(ring, loop_gain(len, sample_rate, t60), V::ZERO);
        }
        let mut allpasses = [(Ring::new(0, 1), V::ZERO); A];
        for k in 0..A {
            let ring = Ring::new(base, allpass_lengths[k]);
            base = ring.end();
            allpasses[k] = (ring, allpass_gains[k]);
        }
        Self {
            combs,
            allpasses,
            rows: base,
            t: 0,
        }
    }
}

#[thermite::no_panic_all]
impl<V, const C: usize, const A: usize> Schroeder<V, C, A> {
    /// Comb delays in samples.
    #[inline(always)]
    pub fn comb_lengths(&self) -> [usize; C] {
        let mut out = [0; C];
        for k in 0..C {
            out[k] = self.combs[k].ring.len();
        }
        out
    }

    /// Allpass delays in samples.
    #[inline(always)]
    pub fn allpass_lengths(&self) -> [usize; A] {
        let mut out = [0; A];
        for k in 0..A {
            out[k] = self.allpasses[k].0.len();
        }
        out
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector, const C: usize, const A: usize> SliceNode<V> for Schroeder<V, C, A> {
    const LATENCY: usize = 8;
    const FMA_OPS: usize = 4 * C + 2 * A;

    #[inline(always)]
    fn buffer_len(&self) -> usize {
        self.rows.saturating_mul(V::LANES)
    }

    #[inline(always)]
    #[may_panic]
    fn tick_p<P: Policy>(&mut self, buf: &mut [V::Element], x: V) -> V {
        // Every ring lies inside rows `0..rows`: one check covers all their accesses.
        assert!(buf.len() >= self.buffer_len(), "buffer shorter than the reverb needs");
        // SAFETY: just checked.
        unsafe { self.tick_unchecked_p::<P>(buf, x) }
    }

    #[inline(always)]
    unsafe fn tick_unchecked_p<P: Policy>(&mut self, buf: &mut [V::Element], x: V) -> V {
        let t = self.t;
        let mut out = V::ZERO;
        for c in &mut self.combs {
            // SAFETY: `new` lays every ring inside rows `0..rows`, and `buf` holds them
            // (this function's contract).
            out += unsafe { c.step::<P>(buf, t, x) };
        }
        // Allpass: z is the delay line's output, and the line stores v.
        for (ring, g) in &self.allpasses {
            // SAFETY: as for the combs.
            let z = unsafe { ring.load::<V>(buf, t) };
            let v = flush::<V, P>(g.nmul_adde(z, out));
            unsafe { ring.store(buf, t, v) };
            out = g.mul_adde(v, z);
        }
        self.t = t.wrapping_add(1);
        out
    }

    #[inline(always)]
    #[may_panic]
    fn reset(&mut self, buf: &mut [V::Element]) {
        buf[..self.rows * V::LANES].fill(V::Element::ZERO);
        for c in &mut self.combs {
            SliceNode::<V>::reset(c, buf);
        }
        self.t = 0;
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector<Lanes = U1>, const C: usize, const A: usize> Schroeder<V, C, A> {
    /// One stream through this single reverb with time in lanes: `io` in place, any
    /// length, `W::LANES` consecutive samples per vector, the memory in `buf` (the same
    /// buffer as [`tick_p`](SliceNode::tick_p)). Calls and ticks may alternate.
    ///
    /// Delay reads and writes and the allpasses are whole vectors, in the same order of
    /// operations as `tick`. Each comb's damping one-pole is an [`AffineScan`]. With no
    /// damping the result equals ticking sample by sample, and otherwise it agrees up to
    /// rounding. A reverb with a delay shorter than `W::LANES` runs sample by sample.
    ///
    /// # Panics
    ///
    /// If `buf` is shorter than [`buffer_len`](SliceNode::buffer_len).
    /// [`process_stream_unchecked_p`](Self::process_stream_unchecked_p) is the form with
    /// no panic.
    #[inline(always)]
    #[may_panic]
    pub fn process_stream_p<W: FloatVector<Element = V::Element>, P: Policy>(
        &mut self,
        buf: &mut [V::Element],
        io: &mut [V::Element],
    ) {
        assert!(buf.len() >= SliceNode::<V>::buffer_len(self), "buffer shorter than the reverb needs");
        // SAFETY: just checked.
        unsafe { self.process_stream_unchecked_p::<W, P>(buf, io) }
    }

    /// [`process_stream_p`](Self::process_stream_p) with no bounds checks on `buf`:
    /// nothing in it can panic.
    ///
    /// # Safety
    ///
    /// `buf` holds at least [`buffer_len`](SliceNode::buffer_len) elements.
    #[inline(always)]
    pub unsafe fn process_stream_unchecked_p<W: FloatVector<Element = V::Element>, P: Policy>(
        &mut self,
        buf: &mut [V::Element],
        io: &mut [V::Element],
    ) {
        // SAFETY: the caller's contract is `schroeder_stream`'s.
        unsafe { schroeder_stream::<V, W, P, C, A>(self, buf, io) }
    }

    /// [`process_stream_p`](Self::process_stream_p) under the default policy.
    ///
    /// # Panics
    ///
    /// As [`process_stream_p`](Self::process_stream_p).
    #[inline(always)]
    #[may_panic]
    pub fn process_stream<W: FloatVector<Element = V::Element>>(&mut self, buf: &mut [V::Element], io: &mut [V::Element]) {
        self.process_stream_p::<W, crate::policy::DefaultAudioPolicy>(buf, io);
    }
}

/// # Safety
///
/// `buf` holds at least [`buffer_len`](SliceNode::buffer_len) elements (`rows`, one lane).
#[thermite::dispatch(W, outline)]
unsafe fn schroeder_stream<V: FloatVector<Lanes = U1>, W: FloatVector<Element = V::Element>, P: Policy, const C: usize, const A: usize>(
    r: &mut Schroeder<V, C, A>,
    buf: &mut [V::Element],
    io: &mut [V::Element],
) {
    let mut shortest = usize::MAX;
    for c in &r.combs {
        shortest = shortest.min(c.ring.len());
    }
    for (ring, _) in &r.allpasses {
        shortest = shortest.min(ring.len());
    }
    // Setup once per call, outside the sample loop. Combs with equal damping share a scan.
    let seed = (C > 0).then(|| r.combs[0].lanes::<W>());
    let (Some(seed), true) = (seed, shortest >= W::LANES) else {
        for e in io.iter_mut() {
            // SAFETY: the caller's contract is `tick_unchecked_p`'s.
            *e = unsafe { r.tick_unchecked_p::<P>(buf, V::splat(*e)) }.extractv(0);
        }
        return;
    };
    let k: [CombLanes<W>; C] = core::array::from_fn(|i| r.combs[i].lanes_like(&seed));
    let mut g = [W::ZERO; A];
    for i in 0..A {
        g[i] = W::splat(r.allpasses[i].1.extractv(0));
    }
    let mut i = 0;
    while i < io.len() {
        let n = W::LANES.min(io.len() - i);
        let t = r.t;
        // SAFETY: `i + n <= io.len()`, and every ring is inside rows `0..rows` of `buf`
        // (the caller's contract) and at least `W::LANES` long.
        unsafe {
            let x = load_n::<W>(io.as_ptr().add(i), n);
            let mut out = W::ZERO;
            // Literal indices: a rolled loop reloads every comb's fields through the stack.
            thermite::__unroll_small!(const for j < C {
                out += r.combs[j].step_lanes::<W, P>(&k[j], buf, t, x, n);
            });
            thermite::__unroll_small!(const for j < A {
                let ring = r.allpasses[j].0;
                let z: W = ring.load_stream(buf, t);
                let v = flush::<W, P>(g[j].nmul_adde(z, out));
                ring.store_stream(buf, t, v, n);
                out = g[j].mul_adde(v, z);
            });
            store_n(out, io.as_mut_ptr().add(i), n);
        }
        r.t = t.wrapping_add(n);
        i += n;
    }
}

/// Moorer's comb delays (Table 2), in tenths of a millisecond, and `g1` at 25 and 50
/// kHz (thousandths).
const MOORER_COMBS: [(usize, i64, i64); 6] = [
    (500, 240, 460),
    (560, 260, 480),
    (610, 280, 500),
    (680, 290, 520),
    (720, 300, 530),
    (780, 320, 550),
];

/// Moorer's reverberator, late part: six lowpass combs (Table 2 delays rounded to the
/// nearest prime at `sample_rate`, damping `g1` on the line through the paper's 25 and
/// 50 kHz columns) summed, then one allpass of 6 ms with gain 0.7. Above 50 kHz the damping
/// keeps the cutoff frequency of the 50 kHz column.
///
/// This is the proportional variant: comb `i` feeds back `g_i = 10^(-3 m_i / (fs
/// t60))` so its DC loop gain gives every comb the same decay time. The paper instead
/// shares one `g` across the combs.
#[inline(always)]
#[thermite::no_panic]
pub fn moorer<V: TranscendentalMath>(sample_rate: u32, t60: V) -> Schroeder<V, 6, 1> {
    let fs = sample_rate as usize;
    let fsv = V::splat(<V::Element as FloatElement>::from_int(
        sample_rate as thermite::LargeInt,
    ));
    let lengths = MOORER_COMBS.map(|(tenth_ms, _, _)| nearest_prime((tenth_ms * fs + 5_000) / 10_000));
    let ap = nearest_prime((6 * fs + 500) / 1000);
    let mut s = Schroeder::new(fsv, t60, lengths, [ap], [const_splat!(ratio <V::Element>: 7 / 10)]);
    // Keeps the loop's DC gain at g: feedback (1 - g1) / (1 - g1) = feedback.
    for (c, &(_, g25, g50)) in s.combs.iter_mut().zip(MOORER_COMBS.iter()) {
        c.damp = if sample_rate <= 50_000 {
            // Linear in fs through the 25 kHz and 50 kHz columns.
            let num = g25 * 25_000 * 1000 + (g50 - g25) * (sample_rate as i64 - 25_000) * 1000;
            V::splat(<V::Element as FloatElement>::from_ratio(
                num as thermite::LargeInt,
                25_000 * 1_000_000,
            ))
        } else {
            // A pole `g` decays by `g^fs` a second, so this keeps the 50 kHz column's cutoff.
            let g50 = V::splat(<V::Element as FloatElement>::from_ratio(g50 as thermite::LargeInt, 1000));
            let fs50: V = const_splat!(int <V::Element>: 50_000);
            g50.powf(fs50 / fsv)
        };
    }
    s
}
