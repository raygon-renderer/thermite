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
mod thiran_tap;

#[cfg(feature = "alloc")]
pub use farrow::{FarrowCoefs, TapFarrow};
#[cfg(feature = "alloc")]
pub use farrow_design::{FarrowMinimax, FarrowMinimaxDesign};
pub use thiran_tap::TapThiran;
pub use fractional::{TapLagrange, Thiran, lagrange, thiran};

/// Fixed integer delay shared by every lane: the output is the
/// input from `samples` samples ago (0 passes it through).
#[derive(Debug, Clone, Copy)]
pub struct Delay {
    rows: usize,
    i: usize,
}

impl Delay {
    /// A delay of `samples` samples (0 passes the input through).
    #[inline(always)]
    pub fn new(samples: usize) -> Self {
        Self {
            rows: samples + 1,
            i: 0,
        }
    }

    /// A delay of `seconds` at `sample_rate` Hz, rounded to the nearest sample
    /// ([`seconds_to_samples`]).
    #[inline(always)]
    pub fn from_seconds<E: FloatElement + ToPrimitive>(seconds: E, sample_rate: E) -> Self {
        Self::new(seconds_to_samples(seconds, sample_rate))
    }
}

impl<V: GenericVector> SliceNode<V> for Delay {
    const LATENCY: usize = 1;
    const FMA_OPS: usize = 1;

    #[inline(always)]
    fn buffer_len(&self) -> usize {
        self.rows * V::LANES
    }

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, buf: &mut [V::Element], x: V) -> V {
        let l = V::LANES;
        x.copy_to_slice(&mut buf[self.i * l..][..l]);
        self.i += 1;
        if self.i >= self.rows {
            self.i = 0;
        }
        V::from_slice(&buf[self.i * l..][..l])
    }

    #[inline(always)]
    fn reset(&mut self, buf: &mut [V::Element]) {
        buf[..self.rows * V::LANES].fill(V::Element::ZERO);
        self.i = 0;
    }
}

/// Ring-buffer bookkeeping for `[row][lane]` rings: a power-of-two row count so
/// wrapping is a mask.
#[derive(Debug, Clone, Copy)]
pub struct Ring {
    /// Rows in the ring, a power of two.
    pub rows: usize,
    /// Current row.
    pub i: usize,
}

impl Ring {
    /// A ring of at least `min_rows` rows (rounded up to a power of two), at row 0.
    #[inline(always)]
    pub fn new(min_rows: usize) -> Self {
        Self {
            rows: min_rows.next_power_of_two(),
            i: 0,
        }
    }

    /// Element indices of rows `i - floor(delay) + offset` for each lane. Lane integer
    /// arithmetic wraps and `rows` is a power of two at most `2^32`, so masking makes
    /// the wrapped value right modulo `rows` for 32- and 64-bit lanes alike (a negative
    /// `offset` enters as its 32-bit two's complement).
    #[inline(always)]
    pub fn indices<V: FloatVectorWithBits>(&self, floor: V::Bits, offset: i32) -> V::Bits
    where
        <V::Bits as GenericVector>::Element: NumCast,
    {
        let row = V::Bits::splat(int(self.i as u32)) - floor + V::Bits::splat(int(offset as u32));
        (row & V::Bits::splat(int((self.rows - 1) as u32))).mullo(V::Bits::splat(int(V::LANES as u32)))
            + V::Bits::indexed()
    }
}
/// A ring of `rows` samples (a power of two) per lane, laid out lane-major: lane `k`'s
/// samples start at `k * stride`, `stride = rows + pad` with `pad = max(LANES, reach)`
/// (`reach` 4 unless set by [`with_reach`](Self::with_reach)), and its first `pad - 1`
/// samples are mirrored past `rows`, so any `pad` consecutive samples of a lane are
/// contiguous. A cubic read is then one load per lane and a transpose instead of four
/// gathers. Positions wrap by masking: lane integer arithmetic wraps and `rows` is a power
/// of two at most `2^32`, so the masked value is right modulo `rows` for 32- and 64-bit
/// lanes alike.
#[derive(Debug, Clone, Copy)]
pub struct LaneRing {
    /// Samples per lane, a power of two.
    pub rows: usize,
    /// Position of the newest sample.
    pub i: usize,
    reach: usize,
}

impl LaneRing {
    /// A ring of at least `min_rows` samples per lane (rounded up to a power of two),
    /// for reads of up to 4 consecutive samples.
    #[inline(always)]
    pub fn new(min_rows: usize) -> Self {
        Self::with_reach(min_rows, 4)
    }

    /// A ring of at least `min_rows` samples per lane, for reads of up to `reach`
    /// consecutive samples (interpolators with more than 4 taps).
    #[inline(always)]
    pub fn with_reach(min_rows: usize, reach: usize) -> Self {
        Self {
            rows: min_rows.next_power_of_two(),
            i: 0,
            reach,
        }
    }

    /// Mirrored samples past `rows`, plus one.
    #[inline(always)]
    fn pad<V: GenericVector>(&self) -> usize {
        if V::LANES > self.reach { V::LANES } else { self.reach }
    }

    /// Elements per lane.
    #[inline(always)]
    pub fn stride<V: GenericVector>(&self) -> usize {
        self.rows + self.pad::<V>()
    }

    /// Elements of memory the ring needs (never zero).
    #[inline(always)]
    #[allow(clippy::len_without_is_empty)]
    pub fn len<V: GenericVector>(&self) -> usize {
        V::LANES * self.stride::<V>()
    }

    /// Moves to the next position and stores `x` there (lane `k` into lane `k`'s ring).
    ///
    /// # Panics
    ///
    /// If `buf` is shorter than [`len`](Self::len).
    #[inline(always)]
    pub fn push<V: FloatVector>(&mut self, buf: &mut [V::Element], x: V) {
        let (l, stride) = (V::LANES, self.stride::<V>());
        assert!(buf.len() >= l * stride, "buffer shorter than the ring");
        self.i = (self.i + 1) & (self.rows - 1);
        let (p, mirror) = (buf.as_mut_ptr(), self.i + 1 < self.pad::<V>());
        let mut k = 0;
        while k < l {
            let e = x.extractv(k);
            // SAFETY: `i < rows`, so both stores land below `(k + 1) * stride`.
            unsafe {
                *p.add(k * stride + self.i) = e;
                if mirror {
                    *p.add(k * stride + self.rows + self.i) = e;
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
    /// `buf` holds at least [`len`](Self::len) elements.
    #[inline(always)]
    pub unsafe fn cubic<V: FloatVectorWithBits>(&self, buf: &[V::Element], floor: V::Bits, frac: V) -> V
    where
        <V::Bits as GenericVector>::Element: NumCast,
    {
        // Oldest of the four samples: 2 before the one `floor` back.
        let start = (V::Bits::splat(int((self.i as u32).wrapping_sub(2))) - floor)
            & V::Bits::splat(int((self.rows - 1) as u32));
        let y = unsafe { self.window::<V, 4>(buf, start) };
        spline(y[3], y[2], y[1], y[0], frac)
    }

    /// `R` consecutive samples per lane (`R` at most the reach) from per-lane positions
    /// `start` (each below `rows`), oldest first: sample `r` of every lane in vector `r`.
    ///
    /// # Safety
    ///
    /// `buf` holds at least [`len`](Self::len) elements.
    #[inline(always)]
    unsafe fn window<V: FloatVectorWithBits, const R: usize>(&self, buf: &[V::Element], start: V::Bits) -> [V; R]
    where
        <V::Bits as GenericVector>::Element: NumCast,
    {
        debug_assert!(R <= self.pad::<V>(), "read longer than the ring's reach");
        let (l, stride) = (V::LANES, self.stride::<V>());
        let mut out = [V::ZERO; R];
        if V::LANES >= R {
            // One load of `LANES` samples per lane, then a transpose.
            let mut m = thermite::generic_array::GenericArray::<V, V::Lanes>::default();
            let mut k = 0;
            while k < l {
                let s = start.extractv(k).to_usize().unwrap_or(0);
                // SAFETY: `s < rows` and `LANES <= pad`, so the load ends inside lane `k`.
                m[k] = unsafe { V::load(buf.as_ptr().add(k * stride + s)) };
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
                let s = start.extractv(k).to_usize().unwrap_or(0);
                let mut r = 0;
                while r < R {
                    // SAFETY: `s < rows` and `R <= pad`.
                    out[r] = out[r].insertv(k, unsafe { *buf.as_ptr().add(k * stride + s + r) });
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
    /// `buf` holds at least [`len`](Self::len) elements.
    #[inline(always)]
    pub unsafe fn linear<V: FloatVectorWithBits>(&self, buf: &[V::Element], floor: V::Bits, frac: V) -> V
    where
        <V::Bits as GenericVector>::Element: NumCast,
    {
        let start = (V::Bits::splat(int((self.i as u32).wrapping_sub(1))) - floor)
            & V::Bits::splat(int((self.rows - 1) as u32));
        let y = unsafe { self.window::<V, 2>(buf, start) };
        frac.mix(y[1], y[0])
    }

    /// Zeroes lane `lane`'s samples.
    #[inline(always)]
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

impl<V: FloatVectorWithBits> Tap<V> {
    /// A tap reaching back up to `max_samples`, starting at the shortest delay.
    #[inline(always)]
    pub fn new(max_samples: usize) -> Self {
        let lo: V = thermite::const_splat!(ratio <V::Element>: 100001 / 100000);
        let hi = V::splat(<V::Element as FloatElement>::from_int(
            max_samples as thermite::LargeInt,
        ))
        .max(lo);
        Self {
            ring: LaneRing::new(max_samples + 3),
            delay: lo,
            lo,
            hi,
        }
    }

    /// A tap reaching back at least `max_seconds` at `sample_rate` Hz (rounded up to
    /// whole samples), starting at the shortest delay.
    #[inline(always)]
    pub fn from_seconds(max_seconds: V::Element, sample_rate: V::Element) -> Self
    where
        V::Element: ToPrimitive,
    {
        Self::new(seconds_to_samples_ceil(max_seconds, sample_rate))
    }
}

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

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, buf: &mut [V::Element], x: V) -> V {
        // Asserts `buf` holds the ring.
        self.ring.push::<V>(buf, x);
        let tap = self.delay.max(self.lo).min(self.hi);
        let floor = tap.floor();
        // SAFETY: `push` checked the length.
        unsafe { self.ring.cubic::<V>(buf, floor.cast::<V::Bits>(), tap - floor) }
    }

    #[inline(always)]
    fn reset(&mut self, buf: &mut [V::Element]) {
        buf[..self.ring.len::<V>()].fill(V::Element::ZERO);
        self.ring.i = 0;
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

impl<V: FloatVectorWithBits> TapLinear<V> {
    /// A tap reaching back up to `max_samples`, starting at no delay.
    #[inline(always)]
    pub fn new(max_samples: usize) -> Self {
        let hi = V::splat(<V::Element as FloatElement>::from_int(
            max_samples as thermite::LargeInt,
        ));
        Self {
            ring: LaneRing::new(max_samples + 2),
            delay: V::ZERO,
            hi,
        }
    }

    /// A tap reaching back at least `max_seconds` at `sample_rate` Hz (rounded up to
    /// whole samples), starting at no delay.
    #[inline(always)]
    pub fn from_seconds(max_seconds: V::Element, sample_rate: V::Element) -> Self
    where
        V::Element: ToPrimitive,
    {
        Self::new(seconds_to_samples_ceil(max_seconds, sample_rate))
    }
}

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

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, buf: &mut [V::Element], x: V) -> V {
        // Asserts `buf` holds the ring.
        self.ring.push::<V>(buf, x);
        let tap = self.delay.max(V::ZERO).min(self.hi);
        let floor = tap.floor();
        // SAFETY: `push` checked the length.
        unsafe { self.ring.linear::<V>(buf, floor.cast::<V::Bits>(), tap - floor) }
    }

    #[inline(always)]
    fn reset(&mut self, buf: &mut [V::Element]) {
        buf[..self.ring.len::<V>()].fill(V::Element::ZERO);
        self.ring.i = 0;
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

impl<V: FloatVector, X> AllNest<V, X> {
    /// An allpass of gain `eta` around `inner`, at rest.
    #[inline(always)]
    pub fn new(eta: V, inner: X) -> Self {
        Self { eta, z: V::ZERO, inner }
    }
}

#[cfg(feature = "alloc")]
impl<V: FloatVector> AllNest<V, crate::node::Owned<V, Delay>> {
    /// Schroeder allpass of `samples` total delay (at least 1) and gain `eta` on every
    /// lane, its line allocated:
    /// `AllNest::new(splat(eta), Owned::new(Delay::new(samples - 1)))`.
    ///
    /// # Panics
    ///
    /// If `samples` is 0.
    #[inline(always)]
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
impl<V: FloatVector> Feedback<V, crate::node::Owned<V, Delay>, crate::node::Gain<V>> {
    /// Feedback comb `y_n = x_{n-D+1} + gain y_{n-D}` of `samples = D` loop delay (at
    /// least 1) on every lane, its line allocated:
    /// `Feedback::new(Owned::new(Delay::new(D - 1)), Gain(splat(gain)))`.
    ///
    /// # Panics
    ///
    /// If `samples` is 0.
    #[inline(always)]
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
