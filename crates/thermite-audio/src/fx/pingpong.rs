//! Stereo delay whose feedback crosses between the channels.

use num_traits::{NumCast, ToPrimitive};
use thermite::generic_array::GenericArray;
use thermite::generic_array::typenum::U1;
use thermite::math::policy::Policy;
use thermite::prelude::*;

use crate::stream::{last_lane, load_n, ring_load, store_n};
use thermite_dsp::delay::LaneRing;
use thermite_dsp::math::{count, flush, flush_n, spline};
use thermite_dsp::scan::AffineScan;

/// Ping-pong delay: two delay lines whose feedback crosses over, so each echo comes from
/// the other side. Per sample, with `$d_l, d_r$` the lines' outputs (cubic reads at
/// `delay` samples, fractional and per lane) and `$s_l, s_r$` the feedback after a
/// one-pole lowpass of coefficient `damping` (0 = no filtering):
///
/// ```math
/// w_l = x_l + f s_r, \quad w_r = x_r + f s_l, \quad y = (1 - m) x + m d.
/// ```
///
/// Feed the input to one side only for the classic bouncing echo. Lanes are independent
/// instances. Each delay must stay at least 2 samples.
#[derive(Debug, Clone, Copy)]
pub struct PingPong<V> {
    ring: LaneRing,
    /// Delay per lane, samples.
    pub delay: V,
    /// Feedback gain (`|f| < 1`).
    pub feedback: V,
    /// One-pole lowpass coefficient in the feedback, 0...1 (0 = none).
    pub damping: V,
    /// Wet share of the output.
    pub mix: V,
    lp: [V; 2],
    hi: V,
}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits> PingPong<V> {
    /// Lines reaching `max_samples` back.
    #[inline(always)]
    pub fn new(max_samples: usize, delay: V, feedback: V, mix: V) -> Self {
        let (ring, max_samples) = LaneRing::for_delay(max_samples, 3, 4);
        Self {
            ring,
            delay,
            feedback,
            damping: V::ZERO,
            mix,
            lp: [V::ZERO; 2],
            hi: count(max_samples),
        }
    }

    /// Elements of buffer both lines need.
    #[inline(always)]
    pub fn buffer_len(&self) -> usize {
        self.ring.len::<V>().saturating_mul(2)
    }

    /// One stereo sample, the lines in `buf` (at least
    /// [`buffer_len`](Self::buffer_len) elements).
    ///
    /// # Panics
    ///
    /// If `buf` is shorter than [`buffer_len`](Self::buffer_len).
    /// [`tick_unchecked_p`](Self::tick_unchecked_p) is the form with no panic.
    #[inline(always)]
    #[may_panic]
    pub fn tick_p<P: Policy>(&mut self, buf: &mut [V::Element], l: V, r: V) -> (V, V)
    where
        <V::Bits as GenericVector>::Element: NumCast,
        V::Bits: VectorIndices<V>,
    {
        assert!(buf.len() >= self.buffer_len(), "buffer shorter than both lines");
        // SAFETY: just checked; no slice reaches a saturated `buffer_len`.
        unsafe { self.tick_unchecked_p::<P>(buf, l, r) }
    }

    /// [`tick_p`](Self::tick_p) with no bounds checks on `buf`: nothing in it can panic.
    ///
    /// # Safety
    ///
    /// `buf` holds at least [`buffer_len`](Self::buffer_len) elements.
    #[inline(always)]
    pub unsafe fn tick_unchecked_p<P: Policy>(&mut self, buf: &mut [V::Element], l: V, r: V) -> (V, V)
    where
        <V::Bits as GenericVector>::Element: NumCast,
        V::Bits: VectorIndices<V>,
    {
        let len = self.ring.len::<V>();
        // SAFETY: `buf` holds `2 * len` elements, per this function's contract.
        let (bl, br) = unsafe { buf.split_at_mut_unchecked(len) };
        let tap = (self.delay.max(V::TWO).min(self.hi)) - V::ONE;
        let floor = tap.floor();
        let (fl, fr) = (floor.cast::<V::Bits>(), tap - floor);
        // SAFETY: both halves hold a ring.
        let dl = unsafe { self.ring.cubic::<V>(bl, fl, fr) };
        let dr = unsafe { self.ring.cubic::<V>(br, fl, fr) };
        let one_minus = V::ONE - self.damping;
        self.lp[0] = one_minus.mul_adde(dl - self.lp[0], self.lp[0]);
        self.lp[1] = one_minus.mul_adde(dr - self.lp[1], self.lp[1]);
        self.lp = flush_n::<V, P, 2>(self.lp);
        let wl = self.feedback.mul_adde(self.lp[1], l);
        let wr = self.feedback.mul_adde(self.lp[0], r);
        // Both rings share one position: push the right line with a copy so the shared
        // index advances once.
        let mut right = self.ring;
        // SAFETY: both halves hold a ring, as above.
        unsafe {
            self.ring.push_unchecked::<V>(bl, wl);
            right.push_unchecked::<V>(br, wr);
        }
        (self.mix.mul_adde(dl - l, l), self.mix.mul_adde(dr - r, r))
    }

    /// Clears both lines.
    #[inline(always)]
    #[may_panic]
    pub fn reset(&mut self, buf: &mut [V::Element]) {
        let n = self.buffer_len();
        buf[..n].fill(V::Element::ZERO);
        self.ring.reset();
        self.lp = [V::ZERO; 2];
    }
}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits<Lanes = U1>> PingPong<V>
where
    <V::Bits as GenericVector>::Element: NumCast,
    V::Bits: VectorIndices<V>,
{
    /// One stereo stream through this single delay with time in lanes: `l` and `r` in
    /// place (equal lengths, any length), `W::LANES` consecutive samples per vector, the
    /// lines in `buf` (the same buffer as [`tick_p`](Self::tick_p)). Calls and ticks may
    /// alternate.
    ///
    /// The delay is held for the call. When its whole-sample part is at least `W::LANES`
    /// (a delay of `W::LANES + 1` samples or more), every lane's cubic read sees only
    /// samples written before the block, so the reads, the feedback crossing and the
    /// writes are whole vectors, the reads a fixed 4-tap FIR at the delay's fraction. The
    /// feedback one-pole is an [`AffineScan`] (W. D. Hillis and G. L. Steele, "Data
    /// parallel algorithms", CACM 29(12), 1986), equal to the sample-at-a-time update up
    /// to rounding. Shorter delays run sample by sample.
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
        pingpong_stream::<V, W, P>(self, buf, l, r);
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
        pingpong_stream::<V, W, crate::policy::DefaultAudioPolicy>(self, buf, l, r);
    }
}

/// Ticks `i0 + 1 ..= i0 + n` of one line (`n` lanes of `v`) pushed into its ring of
/// `rows` samples at `p`, with the mirror of the first `pad - 1` positions past `rows`
/// that the ring's reads rely on.
///
/// # Safety
///
/// `p` points at `rows + pad - 1` writable elements, `rows` is a power of two, and
/// `n <= W::LANES`.
#[inline(always)]
#[thermite::no_panic]
unsafe fn push_lanes<W: FloatVector>(v: W, p: *mut W::Element, rows: usize, pad: usize, i0: usize, n: usize) {
    let s = (i0 + 1) & (rows - 1);
    if n == W::LANES && s + 1 >= pad && s + n <= rows {
        unsafe { v.store(p.add(s)) };
    } else {
        let mut a: GenericArray<W::Element, W::Lanes> = GenericArray::default();
        v.copy_to_slice(&mut a);
        for j in 0..n {
            let q = (s + j) & (rows - 1);
            // SAFETY: `j < n <= LANES`, the array's length, and the ring holds both slots,
            // per this function's contract.
            unsafe {
                let e = *a.get_unchecked(j);
                *p.add(q) = e;
                if q + 1 < pad {
                    *p.add(rows + q) = e;
                }
            }
        }
    }
}

#[thermite::dispatch(W, outline)]
fn pingpong_stream<V: FloatVectorWithBits<Lanes = U1>, W: FloatVector<Element = V::Element>, P: Policy>(
    pp: &mut PingPong<V>,
    buf: &mut [V::Element],
    l: &mut [V::Element],
    r: &mut [V::Element],
) where
    <V::Bits as GenericVector>::Element: NumCast,
    V::Bits: VectorIndices<V>,
{
    assert_eq!(l.len(), r.len(), "left and right differ in length");
    let len = pp.ring.len::<V>();
    // `buffer_len` saturates instead of wrapping, so passing means `buf` holds `2 * len`.
    assert!(buf.len() >= pp.buffer_len(), "buffer shorter than both lines");
    let tap = (pp.delay.max(V::TWO).min(pp.hi)) - V::ONE;
    let floor = tap.floor();
    let whole = floor.cast::<V::Bits>().extractv(0).to_usize().unwrap_or(0);
    if whole < W::LANES {
        for i in 0..l.len() {
            // SAFETY: `buf` holds both lines, asserted above.
            let (yl, yr) = unsafe { pp.tick_unchecked_p::<P>(buf, V::splat(l[i]), V::splat(r[i])) };
            (l[i], r[i]) = (yl.extractv(0), yr.extractv(0));
        }
        return;
    }
    let frac = W::splat((tap - floor).extractv(0));
    let one_minus = (V::ONE - pp.damping).extractv(0);
    let scan = AffineScan::<W>::new(-one_minus);
    let (c, f, m) = (W::splat(one_minus), W::splat(pp.feedback.extractv(0)), W::splat(pp.mix.extractv(0)));
    let rows = pp.ring.rows();
    let pad = pp.ring.stride::<V>() - rows;
    let (bl, br) = buf.split_at_mut(len);
    let (pl, pr) = (bl.as_mut_ptr(), br.as_mut_ptr());
    let mut i = 0;
    while i < l.len() {
        let n = W::LANES.min(l.len() - i);
        let i0 = pp.ring.position();
        // Oldest of lane 0's four samples: 2 before the one `whole` back from the newest.
        let s0 = i0.wrapping_sub(2 + whole) & (rows - 1);
        // SAFETY: every ring position is below `rows` (masked) inside its line's half of
        // `buf` (asserted), and `i + n <= l.len() == r.len()`. Reads all precede the writes,
        // and `whole >= W::LANES` puts every read before tick `t`.
        unsafe {
            let xl = load_n::<W>(l.as_ptr().add(i), n);
            let xr = load_n::<W>(r.as_ptr().add(i), n);
            let mut yl = [W::ZERO; 4];
            let mut yr = [W::ZERO; 4];
            for k in 0..4 {
                let s = (s0 + k) & (rows - 1);
                yl[k] = ring_load::<W>(pl, rows, s);
                yr[k] = ring_load::<W>(pr, rows, s);
            }
            let dl = spline(yl[3], yl[2], yl[1], yl[0], frac);
            let dr = spline(yr[3], yr[2], yr[1], yr[0], frac);
            let lp_l = flush::<W, P>(scan.scan(c * dl, pp.lp[0].extractv(0)));
            let lp_r = flush::<W, P>(scan.scan(c * dr, pp.lp[1].extractv(0)));
            pp.lp = [V::splat(last_lane(lp_l, n)), V::splat(last_lane(lp_r, n))];
            push_lanes(f.mul_adde(lp_r, xl), pl, rows, pad, i0, n);
            push_lanes(f.mul_adde(lp_l, xr), pr, rows, pad, i0, n);
            pp.ring.advance(n);
            store_n(m.mul_adde(dl - xl, xl), l.as_mut_ptr().add(i), n);
            store_n(m.mul_adde(dr - xr, xr), r.as_mut_ptr().add(i), n);
        }
        i += n;
    }
}
