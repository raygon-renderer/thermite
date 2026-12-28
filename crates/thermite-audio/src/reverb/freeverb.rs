//! Freeverb (Jezar at Dreampoint, public domain, June 2000).
//!
//! Lanes are independent reverb instances that share delay lengths, so every delay
//! read is one contiguous row load from a caller's slice ([`SliceNode`]).
//!
//! A single instance (1-lane vectors, the usual case) also runs with time in lanes
//! through `process_stream`: a vector holds `W::LANES` consecutive samples of the one
//! stream. Every comb and allpass delay is at least that long (225 samples and up at
//! 44.1 kHz), so a block's delay reads only see samples written before the block. The
//! allpasses and the delay traffic are then plain vector arithmetic, in the same order
//! of operations as `tick`. Only the combs' damping one-pole recurs across the lanes,
//! and runs as a first-order linear recurrence scan
//! ([`AffineScan`](thermite_dsp::scan::AffineScan), after W. D. Hillis
//! and G. L. Steele, "Data parallel algorithms", CACM 29(12), 1986). The buffer layout
//! and the state are `tick`'s, so the two can alternate on one instance.

use thermite::const_splat;
use thermite::generic_array::typenum::U1;
use thermite::math::policy::Policy;
use thermite::prelude::*;

use super::schroeder::{CombLanes, LowpassComb};
use super::{Ring, scale_44k1};
use crate::stream::{load_n, store_n};
use thermite_dsp::math::flush;
use thermite_dsp::node::SliceNode;

/// Freeverb's "allpass": `out = buf - in`, `buf = in + buf g`. Its transfer function is
/// `(-1 + (1 + g) z^-D) / (1 - g z^-D)`, which is not allpass: with `g = 1/2` the gain
/// is 1 where `z^-D = 1` and 5/3 where `z^-D = -1`.
#[derive(Debug, Clone, Copy)]
pub struct FreeverbAllpass<V> {
    ring: Ring,
    /// The gain `g` per lane (Freeverb uses 1/2).
    pub feedback: V,
    /// Sample counter when the allpass runs alone.
    t: usize,
}

#[thermite::no_panic_all]
impl<V: FloatVector> FreeverbAllpass<V> {
    /// An allpass of `len` samples and gain `feedback`.
    #[inline(always)]
    pub fn new(len: usize, feedback: V) -> Self {
        Self {
            ring: Ring::new(0, len),
            feedback,
            t: 0,
        }
    }

    /// One sample at tick `t`.
    ///
    /// # Safety
    ///
    /// `buf` must hold the ring: `(ring.base + ring.rows) * LANES` elements.
    #[inline(always)]
    unsafe fn step<P: Policy>(&self, buf: &mut [V::Element], t: usize, x: V) -> V {
        let delayed = unsafe { self.ring.load::<V>(buf, t) };
        unsafe {
            self.ring
                .store(buf, t, flush::<V, P>(self.feedback.mul_adde(delayed, x)))
        };
        delayed - x
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> SliceNode<V> for FreeverbAllpass<V> {
    const LATENCY: usize = 4;
    const FMA_OPS: usize = 1;

    #[inline(always)]
    fn buffer_len(&self) -> usize {
        self.ring.end().saturating_mul(V::LANES)
    }

    #[inline(always)]
    #[may_panic]
    fn tick_p<P: Policy>(&mut self, buf: &mut [V::Element], x: V) -> V {
        assert!(buf.len() >= self.buffer_len(), "buffer shorter than the allpass needs");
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
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector<Lanes = U1>> FreeverbAllpass<V> {
    /// Ticks `t..t + n` with time in lanes, gain `g` splatted.
    ///
    /// # Safety
    ///
    /// `buf` must hold the ring, at least `W::LANES` long, and `1 <= n <= W::LANES`.
    #[inline(always)]
    unsafe fn step_lanes<W: FloatVector<Element = V::Element>, P: Policy>(
        &self,
        g: W,
        buf: &mut [V::Element],
        t: usize,
        x: W,
        n: usize,
    ) -> W {
        let delayed: W = unsafe { self.ring.load_stream(buf, t) };
        unsafe { self.ring.store_stream(buf, t, flush::<W, P>(g.mul_adde(delayed, x)), n) };
        delayed - x
    }

    /// One stream through this single allpass with time in lanes: `io` in place, any
    /// length, `W::LANES` consecutive samples per vector, the memory in `buf` (the same
    /// buffer as [`tick_p`](SliceNode::tick_p)). The same operations as ticking sample by
    /// sample, so the same result. An allpass shorter than `W::LANES` runs sample by
    /// sample. Calls and ticks may alternate.
    ///
    /// # Panics
    ///
    /// If `buf` is shorter than [`buffer_len`](SliceNode::buffer_len).
    #[inline(always)]
    #[may_panic]
    pub fn process_stream_p<W: FloatVector<Element = V::Element>, P: Policy>(
        &mut self,
        buf: &mut [V::Element],
        io: &mut [V::Element],
    ) {
        allpass_stream::<V, W, P>(self, buf, io);
    }

    /// [`process_stream_p`](Self::process_stream_p) under the default policy.
    #[inline(always)]
    #[may_panic]
    pub fn process_stream<W: FloatVector<Element = V::Element>>(&mut self, buf: &mut [V::Element], io: &mut [V::Element]) {
        allpass_stream::<V, W, crate::policy::DefaultAudioPolicy>(self, buf, io);
    }
}

#[thermite::dispatch(W, outline)]
fn allpass_stream<V: FloatVector<Lanes = U1>, W: FloatVector<Element = V::Element>, P: Policy>(
    a: &mut FreeverbAllpass<V>,
    buf: &mut [V::Element],
    io: &mut [V::Element],
) {
    assert!(buf.len() >= SliceNode::<V>::buffer_len(a), "buffer shorter than the allpass needs");
    if a.ring.len() < W::LANES {
        for e in io.iter_mut() {
            *e = a.tick_p::<P>(buf, V::splat(*e)).extractv(0);
        }
        return;
    }
    let g = W::splat(a.feedback.extractv(0));
    let mut i = 0;
    while i < io.len() {
        let n = W::LANES.min(io.len() - i);
        // SAFETY: `i + n <= io.len()`, and the ring is inside `buf` (asserted) and at least
        // `W::LANES` long.
        unsafe {
            let x = load_n::<W>(io.as_ptr().add(i), n);
            let y = a.step_lanes::<W, P>(g, buf, a.t, x, n);
            store_n(y, io.as_mut_ptr().add(i), n);
        }
        a.t = a.t.wrapping_add(n);
        i += n;
    }
}

/// Freeverb comb lengths at 44.1 kHz (left channel, right is `+ 23`).
pub const FREEVERB_COMBS: [usize; 8] = [1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617];
/// Freeverb allpass lengths at 44.1 kHz (left channel, right is `+ 23`).
pub const FREEVERB_ALLPASSES: [usize; 4] = [556, 441, 341, 225];
/// Freeverb's left / right length offset at 44.1 kHz.
pub const FREEVERB_STEREO_SPREAD: usize = 23;

/// One Freeverb channel: 8 parallel lowpass combs summed, then 4 allpasses in series,
/// all rings in one slice.
#[derive(Debug, Clone, Copy)]
pub struct FreeverbChannel<V> {
    combs: [LowpassComb<V>; 8],
    allpasses: [FreeverbAllpass<V>; 4],
    rows: usize,
    /// Sample counter driving every ring.
    t: usize,
}

#[thermite::no_panic_all]
impl<V: FloatVector> FreeverbChannel<V> {
    /// The channel with lengths `FREEVERB_* + spread` scaled from 44.1 kHz to
    /// `sample_rate` (spread 0 for left, [`FREEVERB_STEREO_SPREAD`] for right).
    #[inline(always)]
    pub fn new(sample_rate: u32, spread: usize) -> Self {
        let mut base = 0;
        let mut ring = |len: usize| {
            let r = Ring::new(base, scale_44k1(len.saturating_add(spread), sample_rate));
            base = r.end();
            r
        };
        let combs = FREEVERB_COMBS.map(|len| LowpassComb::with_ring(ring(len), V::ZERO, V::ZERO));
        let allpasses = FREEVERB_ALLPASSES.map(|len| FreeverbAllpass {
            ring: ring(len),
            feedback: V::HALF,
            t: 0,
        });
        Self {
            combs,
            allpasses,
            rows: base,
            t: 0,
        }
    }

    /// Sets every comb's feedback and damping.
    #[inline(always)]
    pub fn set_comb(&mut self, feedback: V, damp: V) {
        for c in &mut self.combs {
            (c.feedback, c.damp) = (feedback, damp);
        }
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> SliceNode<V> for FreeverbChannel<V> {
    const LATENCY: usize = 8;
    const FMA_OPS: usize = 40;

    #[inline(always)]
    fn buffer_len(&self) -> usize {
        self.rows.saturating_mul(V::LANES)
    }

    #[inline(always)]
    #[may_panic]
    fn tick_p<P: Policy>(&mut self, buf: &mut [V::Element], x: V) -> V {
        // Every ring lies inside rows `0..rows`: one check covers all their accesses.
        assert!(buf.len() >= self.buffer_len(), "buffer shorter than the channel needs");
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
        for a in &self.allpasses {
            // SAFETY: as for the combs.
            out = unsafe { a.step::<P>(buf, t, out) };
        }
        self.t = t.wrapping_add(1);
        out
    }

    #[inline(always)]
    #[may_panic]
    fn reset(&mut self, buf: &mut [V::Element]) {
        self.t = 0;
        buf[..self.rows * V::LANES].fill(V::Element::ZERO);
        for c in &mut self.combs {
            SliceNode::<V>::reset(c, buf);
        }
        for a in &mut self.allpasses {
            SliceNode::<V>::reset(a, buf);
        }
    }
}

/// A channel's constants for one stream with time in lanes, built once per call.
struct ChannelLanes<W: FloatVector> {
    combs: [CombLanes<W>; 8],
    gains: [W; 4],
}

#[thermite::no_panic_all]
impl<V: FloatVector<Lanes = U1>> FreeverbChannel<V> {
    /// The shortest delay, samples.
    #[inline(always)]
    fn shortest(&self) -> usize {
        let mut m = usize::MAX;
        for c in &self.combs {
            m = m.min(c.ring.len());
        }
        for a in &self.allpasses {
            m = m.min(a.ring.len());
        }
        m
    }

    /// The channel's constants. A comb whose damping matches `like`'s (always, within
    /// Freeverb) copies its scan instead of building one.
    #[inline(always)]
    fn lanes<W: FloatVector<Element = V::Element>>(&self, like: &CombLanes<W>) -> ChannelLanes<W> {
        let c = &self.combs;
        let mut gains = [W::ZERO; 4];
        for i in 0..4 {
            gains[i] = W::splat(self.allpasses[i].feedback.extractv(0));
        }
        ChannelLanes {
            combs: [
                c[0].lanes_like(like),
                c[1].lanes_like(like),
                c[2].lanes_like(like),
                c[3].lanes_like(like),
                c[4].lanes_like(like),
                c[5].lanes_like(like),
                c[6].lanes_like(like),
                c[7].lanes_like(like),
            ],
            gains,
        }
    }

    /// Ticks `self.t..self.t + n` with time in lanes, advancing the counter.
    ///
    /// # Safety
    ///
    /// `buf` must hold `rows` elements, every delay is at least `W::LANES` long, and
    /// `1 <= n <= W::LANES`.
    #[inline(always)]
    unsafe fn step_lanes<W: FloatVector<Element = V::Element>, P: Policy>(
        &mut self,
        k: &ChannelLanes<W>,
        buf: &mut [V::Element],
        x: W,
        n: usize,
    ) -> W {
        let t = self.t;
        let mut out = W::ZERO;
        // Literal indices: a rolled loop reloads every comb's fields through the stack.
        macro_rules! combs {
            ($($i:literal)*) => {$(
                out += unsafe { self.combs[$i].step_lanes::<W, P>(&k.combs[$i], buf, t, x, n) };
            )*};
        }
        macro_rules! allpasses {
            ($($i:literal)*) => {$(
                out = unsafe { self.allpasses[$i].step_lanes::<W, P>(k.gains[$i], buf, t, out, n) };
            )*};
        }
        combs!(0 1 2 3 4 5 6 7);
        allpasses!(0 1 2 3);
        self.t = t.wrapping_add(n);
        out
    }

    /// One stream through this single channel with time in lanes: `io` in place, any
    /// length, `W::LANES` consecutive samples per vector, the memory in `buf` (the same
    /// buffer as [`tick_p`](SliceNode::tick_p)). Calls and ticks may alternate.
    ///
    /// The allpasses and delay traffic are the same operations as `tick`. The combs'
    /// damping one-poles are [`AffineScan`](thermite_dsp::scan::AffineScan)s, so with
    /// damping 0 (or frozen) the result equals ticking sample by sample and otherwise
    /// agrees up to rounding. A channel with a delay shorter than `W::LANES` (very low
    /// sample rates) runs sample by sample.
    ///
    /// # Panics
    ///
    /// If `buf` is shorter than [`buffer_len`](SliceNode::buffer_len).
    #[inline(always)]
    #[may_panic]
    pub fn process_stream_p<W: FloatVector<Element = V::Element>, P: Policy>(
        &mut self,
        buf: &mut [V::Element],
        io: &mut [V::Element],
    ) {
        channel_stream::<V, W, P>(self, buf, io);
    }

    /// [`process_stream_p`](Self::process_stream_p) under the default policy.
    #[inline(always)]
    #[may_panic]
    pub fn process_stream<W: FloatVector<Element = V::Element>>(&mut self, buf: &mut [V::Element], io: &mut [V::Element]) {
        channel_stream::<V, W, crate::policy::DefaultAudioPolicy>(self, buf, io);
    }
}

#[thermite::dispatch(W, outline)]
fn channel_stream<V: FloatVector<Lanes = U1>, W: FloatVector<Element = V::Element>, P: Policy>(
    ch: &mut FreeverbChannel<V>,
    buf: &mut [V::Element],
    io: &mut [V::Element],
) {
    assert!(buf.len() >= ch.rows, "buffer shorter than the channel needs");
    if ch.shortest() < W::LANES {
        for e in io.iter_mut() {
            *e = ch.tick_p::<P>(buf, V::splat(*e)).extractv(0);
        }
        return;
    }
    let k = ch.lanes::<W>(&ch.combs[0].lanes());
    let mut i = 0;
    while i < io.len() {
        let n = W::LANES.min(io.len() - i);
        // SAFETY: `i + n <= io.len()`, and every ring is inside rows `0..rows` of `buf`
        // (asserted) and at least `W::LANES` long.
        unsafe {
            let x = load_n::<W>(io.as_ptr().add(i), n);
            let y = ch.step_lanes::<W, P>(&k, buf, x, n);
            store_n(y, io.as_mut_ptr().add(i), n);
        }
        i += n;
    }
}

/// Freeverb's per-call stereo constants with time in lanes.
struct StereoLanes<W: FloatVector> {
    left: ChannelLanes<W>,
    right: ChannelLanes<W>,
    gain: W,
    wet1: W,
    wet2: W,
    dry: W,
}

#[thermite::dispatch(W, outline)]
fn freeverb_stream<V: FloatVector<Lanes = U1>, W: FloatVector<Element = V::Element>, P: Policy>(
    f: &mut Freeverb<V>,
    buf: &mut [V::Element],
    l: &mut [V::Element],
    r: &mut [V::Element],
) {
    assert_eq!(l.len(), r.len(), "left and right differ in length");
    let split = SliceNode::<V>::buffer_len(&f.left);
    assert!(buf.len() >= f.buffer_len(), "buffer shorter than the reverb needs");
    if f.left.shortest().min(f.right.shortest()) < W::LANES {
        for i in 0..l.len() {
            let (yl, yr) = f.tick_p::<P>(buf, V::splat(l[i]), V::splat(r[i]));
            (l[i], r[i]) = (yl.extractv(0), yr.extractv(0));
        }
        return;
    }
    let (bl, br) = buf.split_at_mut(split);
    let seed = f.left.combs[0].lanes();
    let k = StereoLanes {
        left: f.left.lanes::<W>(&seed),
        right: f.right.lanes::<W>(&seed),
        gain: W::splat(f.gain.extractv(0)),
        wet1: W::splat(f.wet1.extractv(0)),
        wet2: W::splat(f.wet2.extractv(0)),
        dry: W::splat(f.dry.extractv(0)),
    };
    let mut i = 0;
    while i < l.len() {
        let n = W::LANES.min(l.len() - i);
        // SAFETY: `i + n <= l.len() == r.len()`, and each channel's rings are inside its half
        // of `buf` (asserted) and at least `W::LANES` long.
        unsafe {
            let xl = load_n::<W>(l.as_ptr().add(i), n);
            let xr = load_n::<W>(r.as_ptr().add(i), n);
            let input = (xl + xr) * k.gain;
            let wl = f.left.step_lanes::<W, P>(&k.left, bl, input, n);
            let wr = f.right.step_lanes::<W, P>(&k.right, br, input, n);
            let out_l = wl.mul_adde(k.wet1, wr.mul_adde(k.wet2, xl * k.dry));
            let out_r = wr.mul_adde(k.wet1, wl.mul_adde(k.wet2, xr * k.dry));
            store_n(out_l, l.as_mut_ptr().add(i), n);
            store_n(out_r, r.as_mut_ptr().add(i), n);
        }
        i += n;
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector<Lanes = U1>> Freeverb<V> {
    /// One stereo stream through this single reverb with time in lanes: `l` and `r` in
    /// place (equal lengths, any length), `W::LANES` consecutive samples per vector, the
    /// memory in `buf` (the same buffer as [`tick`](Self::tick)). Calls and ticks may
    /// alternate.
    ///
    /// The allpasses, delay traffic and output mix are the same operations as `tick`.
    /// The combs' damping one-poles are
    /// [`AffineScan`](thermite_dsp::scan::AffineScan)s, so with damping 0 (or frozen)
    /// the result equals ticking sample by sample and otherwise agrees up to rounding.
    /// Below about 3.5 kHz sample rate (a delay shorter than `W::LANES`) it runs sample
    /// by sample.
    ///
    /// # Panics
    ///
    /// If `l` and `r` differ in length or `buf` is shorter than
    /// [`buffer_len`](Self::buffer_len).
    #[inline(always)]
    #[may_panic]
    pub fn process_stream_p<W: FloatVector<Element = V::Element>, P: Policy>(
        &mut self,
        buf: &mut [V::Element],
        l: &mut [V::Element],
        r: &mut [V::Element],
    ) {
        freeverb_stream::<V, W, P>(self, buf, l, r);
    }

    /// [`process_stream_p`](Self::process_stream_p) under the default policy.
    #[inline(always)]
    #[may_panic]
    pub fn process_stream<W: FloatVector<Element = V::Element>>(
        &mut self,
        buf: &mut [V::Element],
        l: &mut [V::Element],
        r: &mut [V::Element],
    ) {
        freeverb_stream::<V, W, crate::policy::DefaultAudioPolicy>(self, buf, l, r);
    }
}

/// Freeverb, stereo: one mono send `(left + right) gain` feeds a left and a right
/// [`FreeverbChannel`] (right lengths 23 samples longer at 44.1 kHz), mixed back as
/// `out_l = wet1 l + wet2 r + dry in_l` and mirrored.
///
/// Parameters use Jezar's 0...1 ranges and mapping: room size `v -> 0.28 v + 0.7`
/// (comb feedback), damping `v -> 0.4 v`, wet `v -> 3 v`, dry `v -> 2 v`, width `w ->
/// wet1 = wet (w / 2 + 1/2)`, `wet2 = wet (1 - w) / 2`. Freeze sets feedback 1, damping
/// 0 and input gain 0 (otherwise 0.015).
#[derive(Debug, Clone, Copy)]
pub struct Freeverb<V> {
    left: FreeverbChannel<V>,
    right: FreeverbChannel<V>,
    room_size: V,
    damp: V,
    wet: V,
    dry: V,
    width: V,
    freeze: bool,
    gain: V,
    wet1: V,
    wet2: V,
}

#[thermite::no_panic_all]
impl<V: FloatVector> Freeverb<V> {
    /// Freeverb at `sample_rate` with Jezar's initial settings (room 0.5, damping 0.5,
    /// wet 1/3, dry 0, width 1, no freeze).
    #[inline(always)]
    pub fn new(sample_rate: u32) -> Self {
        let mut f = Self {
            left: FreeverbChannel::new(sample_rate, 0),
            right: FreeverbChannel::new(sample_rate, FREEVERB_STEREO_SPREAD),
            room_size: V::ZERO,
            damp: V::ZERO,
            wet: V::ZERO,
            dry: V::ZERO,
            width: V::ONE,
            freeze: false,
            gain: V::ZERO,
            wet1: V::ZERO,
            wet2: V::ZERO,
        };
        f.set_wet(const_splat!(ratio <V::Element>: 1 / 3));
        f.set_room_size(V::HALF);
        f.set_damp(V::HALF);
        f
    }

    /// Room size, 0...1.
    #[inline(always)]
    pub fn set_room_size(&mut self, v: V) {
        self.room_size = v.mul_adde(
            const_splat!(ratio <V::Element>: 28 / 100),
            const_splat!(ratio <V::Element>: 7 / 10),
        );
        self.update();
    }

    /// Damping, 0...1.
    #[inline(always)]
    pub fn set_damp(&mut self, v: V) {
        self.damp = v * const_splat!(ratio <V::Element>: 4 / 10);
        self.update();
    }

    /// Wet level, 0...1 (scaled by 3).
    #[inline(always)]
    pub fn set_wet(&mut self, v: V) {
        self.wet = v * const_splat!(int <V::Element>: 3);
        self.update();
    }

    /// Dry level, 0...1 (scaled by 2).
    #[inline(always)]
    pub fn set_dry(&mut self, v: V) {
        self.dry = v * V::TWO;
    }

    /// Stereo width, 0...1.
    #[inline(always)]
    pub fn set_width(&mut self, v: V) {
        self.width = v;
        self.update();
    }

    /// Freeze: infinite sustain of what is in the reverb, no new input.
    #[inline(always)]
    pub fn set_freeze(&mut self, freeze: bool) {
        self.freeze = freeze;
        self.update();
    }

    /// Jezar's `update()`.
    #[inline(always)]
    fn update(&mut self) {
        self.wet1 = self.wet * self.width.mul_adde(V::HALF, V::HALF);
        self.wet2 = self.wet * ((V::ONE - self.width) * V::HALF);
        let (feedback, damp) = if self.freeze {
            (V::ONE, V::ZERO)
        } else {
            (self.room_size, self.damp)
        };
        self.gain = if self.freeze {
            V::ZERO
        } else {
            const_splat!(ratio <V::Element>: 15 / 1000)
        };
        self.left.set_comb(feedback, damp);
        self.right.set_comb(feedback, damp);
    }

    /// Elements of buffer needed (both channels).
    #[inline(always)]
    pub fn buffer_len(&self) -> usize {
        SliceNode::<V>::buffer_len(&self.left).saturating_add(SliceNode::<V>::buffer_len(&self.right))
    }

    /// One stereo sample with the reverb's memory in `buf` ([`buffer_len`](Self::buffer_len)
    /// elements, the same buffer every call).
    ///
    /// # Panics
    ///
    /// If `buf` is shorter than [`buffer_len`](Self::buffer_len).
    /// [`tick_unchecked_p`](Self::tick_unchecked_p) is the form with no panic.
    #[inline(always)]
    #[may_panic]
    pub fn tick_p<P: Policy>(&mut self, buf: &mut [V::Element], l: V, r: V) -> (V, V) {
        assert!(buf.len() >= self.buffer_len(), "buffer shorter than the reverb needs");
        // SAFETY: just checked.
        unsafe { self.tick_unchecked_p::<P>(buf, l, r) }
    }

    /// [`tick_p`](Self::tick_p) with no bounds checks on `buf`: nothing in it can panic.
    ///
    /// # Safety
    ///
    /// `buf` holds at least [`buffer_len`](Self::buffer_len) elements.
    #[inline(always)]
    pub unsafe fn tick_unchecked_p<P: Policy>(&mut self, buf: &mut [V::Element], l: V, r: V) -> (V, V) {
        // SAFETY: the left channel's length is part of `buffer_len() <= buf.len()`, and
        // the right half keeps the rest, at least the right channel's length.
        let (bl, br) = unsafe { buf.split_at_mut_unchecked(SliceNode::<V>::buffer_len(&self.left)) };
        let input = (l + r) * self.gain;
        // SAFETY: as above.
        let (wl, wr) = unsafe {
            (
                self.left.tick_unchecked_p::<P>(bl, input),
                self.right.tick_unchecked_p::<P>(br, input),
            )
        };
        let out_l = wl.mul_adde(self.wet1, wr.mul_adde(self.wet2, l * self.dry));
        let out_r = wr.mul_adde(self.wet1, wl.mul_adde(self.wet2, r * self.dry));
        (out_l, out_r)
    }

    /// [`tick_p`](Self::tick_p) under the default policy.
    #[inline(always)]
    #[may_panic]
    pub fn tick(&mut self, buf: &mut [V::Element], l: V, r: V) -> (V, V) {
        self.tick_p::<crate::policy::DefaultAudioPolicy>(buf, l, r)
    }

    /// Clears the signal state in `buf` and in both channels, keeping the tuning.
    #[inline(always)]
    #[may_panic]
    pub fn reset(&mut self, buf: &mut [V::Element]) {
        let (bl, br) = buf.split_at_mut(SliceNode::<V>::buffer_len(&self.left));
        SliceNode::<V>::reset(&mut self.left, bl);
        SliceNode::<V>::reset(&mut self.right, br);
    }
}

/// [`Freeverb`] with its buffer allocated.
#[cfg(feature = "alloc")]
pub struct OwnedFreeverb<V: FloatVector> {
    /// The reverb. Its delay memory is the allocated buffer.
    pub reverb: Freeverb<V>,
    buf: alloc::vec::Vec<V::Element>,
}

#[cfg(feature = "alloc")]
#[thermite::no_panic_all]
impl<V: FloatVector> OwnedFreeverb<V> {
    /// Allocates a zeroed buffer for `reverb`.
    #[inline(always)]
    #[may_panic]
    pub fn new(reverb: Freeverb<V>) -> Self {
        let buf = alloc::vec![V::Element::ZERO; reverb.buffer_len()];
        Self { reverb, buf }
    }

    /// One stereo sample: [`Freeverb::tick`] in the owned buffer.
    #[inline(always)]
    #[may_panic]
    pub fn tick(&mut self, l: V, r: V) -> (V, V) {
        self.reverb.tick(&mut self.buf, l, r)
    }

    /// Clears the reverb's signal state ([`Freeverb::reset`]).
    #[inline(always)]
    #[may_panic]
    pub fn reset(&mut self) {
        self.reverb.reset(&mut self.buf);
    }
}

#[cfg(feature = "alloc")]
#[thermite::no_panic_all]
impl<V: FloatVector<Lanes = U1>> OwnedFreeverb<V> {
    /// One stereo stream with time in lanes: [`Freeverb::process_stream`] in the owned
    /// buffer.
    #[inline(always)]
    #[may_panic]
    pub fn process_stream<W: FloatVector<Element = V::Element>>(&mut self, l: &mut [V::Element], r: &mut [V::Element]) {
        self.reverb.process_stream::<W>(&mut self.buf, l, r);
    }
}
