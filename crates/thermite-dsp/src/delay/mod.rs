//! Delay lines, taps and feedback.
//!
//! The delay lines are [`SliceNode`]s: their ring buffer is a caller's slice of
//! elements, laid out `[row][lane]` (one row per sample) for [`Delay`] and one history
//! per lane for the fractional taps, whose reads are then contiguous. Wrap them in
//! [`Borrowed`](crate::node::Borrowed) or [`Owned`](crate::node::Owned) to get a
//! [`Node`]. Delays are in samples: a time `t` in seconds is `round(t * sample_rate)`.
//!
//! # Modulated delays
//!
//! Reading a sinusoid `$x_n = \sin \omega n$` at a moving delay `$d_n$` should give the
//! phase-modulated `$\sin \omega (n - d_n)$`. An FIR interpolator ([`TapLinear`],
//! [`Tap`], [`TapLagrange`], [`TapFarrow`]) with taps `$h_k(d)$` gives exactly
//! `$\operatorname{Im}(e^{j\omega n} H(\omega, d_n))$`, so its error at every sample is
//! `$\operatorname{Im}(e^{j\omega n} E(\omega, d_n))$` with `$E(\omega, d) = H(\omega,
//! d) - e^{-j\omega d}$`: memoryless, bounded by the interpolator's frequency-response
//! error at the input frequency however fast the delay moves, and no transients. Linear
//! interpolation's worst case, half-way between samples, is `$|E| = 1 - \cos(\omega/2)$`
//! (a loss of high frequencies that varies with the delay). Higher Lagrange orders
//! shrink it near DC, and a least-squares or minimax Farrow design spreads a fixed error
//! over a chosen band.
//!
//! The Thiran allpass ([`Thiran`]) has no gain error, only a phase error, but it is
//! recursive. Its deviation from the frozen-filter response is the output of its
//! all-pole part driven by a residual, which for a smoothly moving delay is first order
//! in the delay's rate of change. Fed from an integer tap, it also clicks whenever the
//! delay crosses a whole sample: the integer tap steps while the allpass keeps
//! feed-forward history from the old tap, and the residual becomes a one-sample
//! difference of the input, about `$2 \sin(\omega/2)$` times its amplitude. Reading the
//! feed-forward samples from the line at the current integer delay ([`TapThiran`]) removes
//! that term. For chorus, flanger or vibrato prefer the FIR taps, and keep the allpass for
//! fixed or slowly moving delays inside feedback loops, where its unit gain matters
//! (J. O. Smith, "Physical Audio Signal Processing", W3K Publishing, 2010, section
//! "Delay-Line Interpolation").

use num_traits::{NumCast, ToPrimitive};
use thermite::math::policy::Policy;
use thermite::prelude::*;

use crate::math::{flush, int, seconds_to_samples, seconds_to_samples_ceil, spline};
use crate::node::{Node, SliceNode};

#[cfg(feature = "alloc")]
mod farrow;
#[cfg(feature = "alloc")]
mod farrow_design;
mod fractional;
mod rings;
mod thiran_tap;

#[cfg(feature = "alloc")]
pub use farrow::{FarrowCoefs, TapFarrow};
#[cfg(feature = "alloc")]
pub use farrow_design::{FarrowMinimax, FarrowMinimaxDesign};
pub use thiran_tap::TapThiran;
pub use fractional::{TapLagrange, Thiran, lagrange, thiran};
pub(crate) use rings::RowCursor;
pub use rings::{Delay, LaneRing, Ring};

#[thermite::no_panic_all]
impl Delay {
    /// A delay of `seconds` at `sample_rate` Hz, rounded to the nearest sample
    /// ([`seconds_to_samples`]).
    #[inline(always)]
    #[may_panic]
    pub fn from_seconds<E: FloatElement + ToPrimitive>(seconds: E, sample_rate: E) -> Self {
        Self::new(seconds_to_samples(seconds, sample_rate))
    }
}

#[thermite::no_panic_all]
impl<V: GenericVector> SliceNode<V> for Delay {
    const LATENCY: usize = 1;
    const FMA_OPS: usize = 1;

    #[inline(always)]
    fn buffer_len(&self) -> usize {
        self.cursor.buffer_len_for(V::LANES)
    }

    // Indexes the caller's buffer, checked. `tick_unchecked_p` is the form with no panic.
    #[inline(always)]
    #[may_panic]
    fn tick_p<P: Policy>(&mut self, buf: &mut [V::Element], x: V) -> V {
        let l = V::LANES;
        x.copy_to_slice(&mut buf[self.cursor.row() * l..][..l]);
        self.cursor.step();
        V::from_slice(&buf[self.cursor.row() * l..][..l])
    }

    #[inline(always)]
    unsafe fn tick_unchecked_p<P: Policy>(&mut self, buf: &mut [V::Element], x: V) -> V {
        let l = V::LANES;
        let p = buf.as_mut_ptr();
        // SAFETY: `buf` holds `buffer_len` elements, which therefore did not saturate (no
        // buffer holds `usize::MAX` of them), so `offset`'s row is inside it (proved in
        // `rings`).
        unsafe { x.store_unaligned(p.add(self.cursor.offset(l))) };
        self.cursor.step();
        // SAFETY: as above.
        unsafe { V::load_unaligned(p.add(self.cursor.offset(l))) }
    }

    #[inline(always)]
    #[may_panic]
    fn reset(&mut self, buf: &mut [V::Element]) {
        buf[..self.cursor.buffer_len_for(V::LANES)].fill(V::Element::ZERO);
        self.cursor.rewind();
    }
}

#[thermite::no_panic_all]
impl Ring {
    /// Element indices of rows `i - floor(delay) + offset` for each lane. Lane integer
    /// arithmetic wraps and `rows` is a power of two at most `2^32` (2^25 from
    /// [`new`](Self::new)), so masking makes the wrapped value right modulo `rows` for
    /// 32- and 64-bit lanes alike (a negative `offset` enters as its 32-bit two's
    /// complement).
    #[inline(always)]
    pub fn indices<V: FloatVectorWithBits>(&self, floor: V::Bits, offset: i32) -> V::Bits
    where
        <V::Bits as GenericVector>::Element: NumCast,
    {
        let row = V::Bits::splat(int(self.position_u32())) - floor + V::Bits::splat(int(offset as u32));
        (row & V::Bits::splat(int(self.mask_u32()))).mullo(V::Bits::splat(int(V::LANES as u32)))
            + V::Bits::indexed()
    }
}

#[thermite::no_panic_all]
impl LaneRing {
    /// Elements per lane.
    #[inline(always)]
    pub fn stride<V: GenericVector>(&self) -> usize {
        self.stride_for(V::LANES)
    }

    /// Elements of memory the ring needs (never zero).
    #[inline(always)]
    #[allow(clippy::len_without_is_empty)]
    pub fn len<V: GenericVector>(&self) -> usize {
        self.len_for(V::LANES)
    }

    /// Moves to the next position and stores `x` there (lane `k` into lane `k`'s ring).
    ///
    /// # Panics
    ///
    /// If `buf` is shorter than [`len`](Self::len).
    #[inline(always)]
    #[may_panic]
    pub fn push<V: FloatVector>(&mut self, buf: &mut [V::Element], x: V) {
        assert!(buf.len() >= self.len::<V>(), "buffer shorter than the ring");
        // SAFETY: just checked.
        unsafe { self.push_unchecked::<V>(buf, x) }
    }

    /// [`push`](Self::push) without the length test.
    ///
    /// # Safety
    ///
    /// `buf` holds at least [`len`](Self::len) elements.
    #[inline(always)]
    pub unsafe fn push_unchecked<V: FloatVector>(&mut self, buf: &mut [V::Element], x: V) {
        let (l, stride) = (V::LANES, self.stride::<V>());
        self.advance(1);
        let (p, mirror) = (buf.as_mut_ptr(), self.mirrors(l));
        let mut k = 0;
        while k < l {
            let e = x.extractv(k);
            // SAFETY: `buf` holds `len` elements, which therefore did not saturate (no
            // buffer holds `usize::MAX` of them), so both slots are below it (proved in
            // `rings`).
            unsafe {
                *p.add(self.slot(l, stride, k)) = e;
                if mirror {
                    *p.add(self.mirror_slot(l, stride, k)) = e;
                }
            }
            k += 1;
        }
    }

    /// Catmull-Rom read per lane at `floor + frac` samples back from the newest sample
    /// (`floor >= 1`, at most `rows - 2`, `floor` as integer lanes): the same values and
    /// arithmetic as [`spline`] over the four gathered rows.
    ///
    /// # Safety
    ///
    /// `buf` holds at least [`len`](Self::len) elements, and the ring's reach (4 unless set by
    /// [`with_reach`](Self::with_reach) or [`for_delay`](Self::for_delay)) or `V::LANES` is at
    /// least 4.
    #[inline(always)]
    pub unsafe fn cubic<V: FloatVectorWithBits>(&self, buf: &[V::Element], floor: V::Bits, frac: V) -> V
    where
        <V::Bits as GenericVector>::Element: NumCast,
    {
        // Oldest of the four samples: 2 before the one `floor` back.
        let start = (V::Bits::splat(int(self.position_u32().wrapping_sub(2))) - floor)
            & V::Bits::splat(int(self.mask_u32()));
        let y = unsafe { self.window::<V, 4>(buf, start) };
        spline(y[3], y[2], y[1], y[0], frac)
    }

    /// `R` consecutive samples per lane (`R` at most the reach) from per-lane positions
    /// `start` (each below `rows`), oldest first: sample `r` of every lane in vector `r`.
    ///
    /// # Safety
    ///
    /// `buf` holds at least [`len`](Self::len) elements, and `R` is at most the larger of the
    /// ring's reach and `V::LANES`.
    #[inline(always)]
    unsafe fn window<V: FloatVectorWithBits, const R: usize>(&self, buf: &[V::Element], start: V::Bits) -> [V; R]
    where
        <V::Bits as GenericVector>::Element: NumCast,
    {
        debug_assert!(R <= self.pad_for(V::LANES), "read longer than the ring's reach");
        let (l, stride) = (V::LANES, self.stride::<V>());
        let mut out = [V::ZERO; R];
        // SAFETY (both branches): `buf` holds `len` elements, which therefore did not
        // saturate, and `s < rows` (masked by the callers), so the `pad` samples from
        // `read_offset` are inside lane `k` (proved in `rings`); `LANES` and `R` are at
        // most `pad`.
        if V::LANES >= R {
            // One load of `LANES` samples per lane, then a transpose.
            let mut m = thermite::generic_array::GenericArray::<V, V::Lanes>::default();
            let mut k = 0;
            while k < l {
                let s = start.extractv(k).to_usize().unwrap_or(0);
                m[k] = unsafe { V::load(buf.as_ptr().add(self.read_offset(l, stride, k, s))) };
                k += 1;
            }
            let y = V::transpose_lanes(m);
            let mut r = 0;
            while r < R {
                out[r] = y[r];
                r += 1;
            }
        } else {
            let mut k = 0;
            while k < l {
                let at = self.read_offset(l, stride, k, start.extractv(k).to_usize().unwrap_or(0));
                let mut r = 0;
                while r < R {
                    out[r] = out[r].insertv(k, unsafe { *buf.as_ptr().add(at + r) });
                    r += 1;
                }
                k += 1;
            }
        }
        out
    }

    /// Linear read per lane at `floor + frac` samples back from the newest sample
    /// (`floor <= rows - 2`): linear interpolation between the samples `floor` and
    /// `floor + 1` back.
    ///
    /// # Safety
    ///
    /// `buf` holds at least [`len`](Self::len) elements, and the ring's reach (4 unless set by
    /// [`with_reach`](Self::with_reach) or [`for_delay`](Self::for_delay)) or `V::LANES` is at
    /// least 2.
    #[inline(always)]
    pub unsafe fn linear<V: FloatVectorWithBits>(&self, buf: &[V::Element], floor: V::Bits, frac: V) -> V
    where
        <V::Bits as GenericVector>::Element: NumCast,
    {
        let start = (V::Bits::splat(int(self.position_u32().wrapping_sub(1))) - floor)
            & V::Bits::splat(int(self.mask_u32()));
        let y = unsafe { self.window::<V, 2>(buf, start) };
        frac.mix(y[1], y[0])
    }

    /// Zeroes lane `lane`'s samples.
    #[inline(always)]
    #[may_panic]
    pub fn clear_lane<V: GenericVector>(&self, buf: &mut [V::Element], lane: usize) {
        let stride = self.stride::<V>();
        buf[lane * stride..][..stride].fill(V::Element::ZERO);
    }
}

/// Variable fractional delay with cubic (Catmull-Rom) interpolation:
/// each lane reads at its own `delay` (in samples), clamped to `1.00001..=max`.
pub struct Tap<V> {
    ring: LaneRing,
    /// Delay per lane, in samples.
    pub delay: V,
    lo: V,
    hi: V,
}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits> Tap<V> {
    /// A tap reaching back up to `max_samples`, starting at the shortest delay.
    #[inline(always)]
    pub fn new(max_samples: usize) -> Self {
        let lo: V = thermite::const_splat!(ratio <V::Element>: 100001 / 100000);
        let (ring, max_samples) = LaneRing::for_delay(max_samples, 3, 4);
        let hi = V::splat(<V::Element as FloatElement>::from_int(
            max_samples as thermite::LargeInt,
        ))
        .max(lo);
        Self {
            ring,
            delay: lo,
            lo,
            hi,
        }
    }

    /// A tap reaching back at least `max_seconds` at `sample_rate` Hz (rounded up to
    /// whole samples), starting at the shortest delay.
    #[inline(always)]
    #[may_panic]
    pub fn from_seconds(max_seconds: V::Element, sample_rate: V::Element) -> Self
    where
        V::Element: ToPrimitive,
    {
        Self::new(seconds_to_samples_ceil(max_seconds, sample_rate))
    }
}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits> SliceNode<V> for Tap<V>
where
    <V::Bits as GenericVector>::Element: NumCast,
    V::Bits: VectorIndices<V>,
{
    // A transposed read and a spline. The ring index is the only recurrence.
    const LATENCY: usize = 1;
    const FMA_OPS: usize = 12;

    #[inline(always)]
    fn buffer_len(&self) -> usize {
        self.ring.len::<V>()
    }

    // Checks the buffer once. `tick_unchecked_p` is the form with no panic.
    #[inline(always)]
    #[may_panic]
    fn tick_p<P: Policy>(&mut self, buf: &mut [V::Element], x: V) -> V {
        assert!(buf.len() >= self.ring.len::<V>(), "buffer shorter than the ring");
        // SAFETY: just checked.
        unsafe { self.tick_unchecked_p::<P>(buf, x) }
    }

    #[inline(always)]
    unsafe fn tick_unchecked_p<P: Policy>(&mut self, buf: &mut [V::Element], x: V) -> V {
        // SAFETY: `buf` holds the ring, per this function's contract.
        unsafe { self.ring.push_unchecked::<V>(buf, x) };
        let tap = self.delay.max(self.lo).min(self.hi);
        let floor = tap.floor();
        // SAFETY: `buf` holds the ring, as above.
        unsafe { self.ring.cubic::<V>(buf, floor.cast::<V::Bits>(), tap - floor) }
    }

    #[inline(always)]
    #[may_panic]
    fn reset(&mut self, buf: &mut [V::Element]) {
        buf[..self.ring.len::<V>()].fill(V::Element::ZERO);
        self.ring.reset();
    }
}

/// Variable fractional delay with linear interpolation: each
/// lane reads at its own `delay` (in samples), clamped to `0..=max`.
pub struct TapLinear<V> {
    ring: LaneRing,
    /// Delay per lane, in samples.
    pub delay: V,
    hi: V,
}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits> TapLinear<V> {
    /// A tap reaching back up to `max_samples`, starting at no delay.
    #[inline(always)]
    pub fn new(max_samples: usize) -> Self {
        let (ring, max_samples) = LaneRing::for_delay(max_samples, 2, 4);
        let hi = V::splat(<V::Element as FloatElement>::from_int(
            max_samples as thermite::LargeInt,
        ));
        Self {
            ring,
            delay: V::ZERO,
            hi,
        }
    }

    /// A tap reaching back at least `max_seconds` at `sample_rate` Hz (rounded up to
    /// whole samples), starting at no delay.
    #[inline(always)]
    #[may_panic]
    pub fn from_seconds(max_seconds: V::Element, sample_rate: V::Element) -> Self
    where
        V::Element: ToPrimitive,
    {
        Self::new(seconds_to_samples_ceil(max_seconds, sample_rate))
    }
}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits> SliceNode<V> for TapLinear<V>
where
    <V::Bits as GenericVector>::Element: NumCast,
    V::Bits: VectorIndices<V>,
{
    const LATENCY: usize = 1;
    const FMA_OPS: usize = 4;

    #[inline(always)]
    fn buffer_len(&self) -> usize {
        self.ring.len::<V>()
    }

    // Checks the buffer once. `tick_unchecked_p` is the form with no panic.
    #[inline(always)]
    #[may_panic]
    fn tick_p<P: Policy>(&mut self, buf: &mut [V::Element], x: V) -> V {
        assert!(buf.len() >= self.ring.len::<V>(), "buffer shorter than the ring");
        // SAFETY: just checked.
        unsafe { self.tick_unchecked_p::<P>(buf, x) }
    }

    #[inline(always)]
    unsafe fn tick_unchecked_p<P: Policy>(&mut self, buf: &mut [V::Element], x: V) -> V {
        // SAFETY: `buf` holds the ring, per this function's contract.
        unsafe { self.ring.push_unchecked::<V>(buf, x) };
        let tap = self.delay.max(V::ZERO).min(self.hi);
        let floor = tap.floor();
        // SAFETY: `buf` holds the ring, as above.
        unsafe { self.ring.linear::<V>(buf, floor.cast::<V::Bits>(), tap - floor) }
    }

    #[inline(always)]
    #[may_panic]
    fn reset(&mut self, buf: &mut [V::Element]) {
        buf[..self.ring.len::<V>()].fill(V::Element::ZERO);
        self.ring.reset();
    }
}

/// Nested allpass around an inner node: `v = x - eta z`,
/// `y = eta v + z`, `z = inner(v)`. Around a delay it is a Schroeder allpass. The
/// inner output is held for a sample, so a total delay of `D` uses `Delay::new(D - 1)`.
/// `|eta| < 1`.
#[derive(Debug, Clone, Copy)]
pub struct AllNest<V, X> {
    /// Allpass gain per lane.
    pub eta: V,
    z: V,
    /// The nested node, usually a delay.
    pub inner: X,
}

#[thermite::no_panic_all]
impl<V: FloatVector, X> AllNest<V, X> {
    /// An allpass of gain `eta` around `inner`, at rest.
    #[inline(always)]
    pub fn new(eta: V, inner: X) -> Self {
        Self { eta, z: V::ZERO, inner }
    }
}

#[cfg(feature = "alloc")]
#[thermite::no_panic_all]
impl<V: FloatVector> AllNest<V, crate::node::Owned<V, Delay>> {
    /// Schroeder allpass of `samples` total delay (at least 1) and gain `eta` on every
    /// lane, its line allocated:
    /// `AllNest::new(splat(eta), Owned::new(Delay::new(samples - 1)))`.
    ///
    /// # Panics
    ///
    /// If `samples` is 0.
    #[inline(always)]
    #[may_panic]
    pub fn schroeder(eta: V::Element, samples: usize) -> Self {
        assert!(samples >= 1, "a Schroeder allpass needs at least one sample of delay");
        Self::new(V::splat(eta), crate::node::Owned::new(Delay::new(samples - 1)))
    }
}

impl<V: FloatVector, X: Node<V>> Node<V> for AllNest<V, X> {
    const LATENCY: usize = X::LATENCY + 8;
    const FMA_OPS: usize = X::FMA_OPS + 2;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        let v = self.eta.nmul_adde(self.z, x);
        let y = self.eta.mul_adde(v, self.z);
        self.z = flush::<V, P>(self.inner.tick_p::<P>(v));
        y
    }

    #[inline(always)]
    fn reset(&mut self) {
        self.z = V::ZERO;
        self.inner.reset();
    }
}

/// Feedback loop: `y = forward(x + fb)`, `fb = back(y)`,
/// where `fb` is held for a sample (an implicit one-sample loop delay). A delay as
/// `forward` and a gain as `back` make a comb filter.
#[derive(Debug, Clone, Copy)]
pub struct Feedback<V, X, U> {
    /// The forward path, `y = forward(x + fb)`.
    pub forward: X,
    /// The feedback path, `fb = back(y)`.
    pub back: U,
    value: V,
}

#[thermite::no_panic_all]
impl<V: FloatVector, X, U> Feedback<V, X, U> {
    /// A loop of `forward` and `back`, at rest.
    #[inline(always)]
    pub fn new(forward: X, back: U) -> Self {
        Self {
            forward,
            back,
            value: V::ZERO,
        }
    }
}

#[cfg(feature = "alloc")]
#[thermite::no_panic_all]
impl<V: FloatVector> Feedback<V, crate::node::Owned<V, Delay>, crate::node::Gain<V>> {
    /// Feedback comb `y_n = x_{n-D+1} + gain y_{n-D}` of `samples = D` loop delay (at
    /// least 1) on every lane, its line allocated:
    /// `Feedback::new(Owned::new(Delay::new(D - 1)), Gain(splat(gain)))`.
    ///
    /// # Panics
    ///
    /// If `samples` is 0.
    #[inline(always)]
    #[may_panic]
    pub fn comb(samples: usize, gain: V::Element) -> Self {
        assert!(samples >= 1, "a feedback comb needs at least one sample of delay");
        Self::new(
            crate::node::Owned::new(Delay::new(samples - 1)),
            crate::node::Gain::splat(gain),
        )
    }
}

impl<V: FloatVector, X: Node<V>, U: Node<V>> Node<V> for Feedback<V, X, U> {
    const LATENCY: usize = X::LATENCY + U::LATENCY + 3;
    const FMA_OPS: usize = X::FMA_OPS + U::FMA_OPS;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        let y = self.forward.tick_p::<P>(x + self.value);
        self.value = flush::<V, P>(self.back.tick_p::<P>(y));
        y
    }

    #[inline(always)]
    fn reset(&mut self) {
        self.value = V::ZERO;
        self.forward.reset();
        self.back.reset();
    }
}
