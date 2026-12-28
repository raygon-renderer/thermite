//! Plucked strings: Karplus-Strong loops, one string per lane.
//!
//! Each lane is its own string with its own pitch, so the loop lengths differ per lane:
//! the delay memory is a power-of-two ring of rows in a caller's slice
//! ([`SliceNode`]) read by a gather. A string starts silent, and `excite` fills its loop
//! with a pluck.
//!
//! - [`Pluck`]: Karplus-Strong with a 3-point damping FIR and an
//!   allpass tuning filter.
//! - [`KsString`]: the extended Karplus-Strong string of Jaffe and Smith, "Extensions
//!   of the Karplus-Strong plucked-string algorithm", CMJ 7(2), 1983: a two-point
//!   average, a loss factor per period, an allpass for the fractional period, and a
//!   lowpassed noise pluck with a pick-position comb.
//! - [`Strum`]: renders a chord of [`KsString`]s, one string after another.

use num_traits::{NumCast, ToPrimitive};
use thermite::const_splat;
use thermite::math::TranscendentalMath;
use thermite::math::policy::Policy;
use thermite::prelude::*;

use thermite_dsp::delay::Ring;
use thermite_dsp::math::flush;
use thermite_dsp::node::{Node, SliceNode};
use thermite_dsp::noise::Noise;

/// Loop length of each lane as an index.
#[inline(always)]
fn lane_len<V: FloatVectorWithBits>(n: V::Bits, i: usize) -> usize
where
    <V::Bits as GenericVector>::Element: NumCast,
{
    n.extractv(i).to_usize().expect("loop length fits usize")
}

/// The longest lane's loop length.
#[inline(always)]
#[thermite::no_panic]
fn max_len<V: FloatVectorWithBits>(n: V::Bits) -> usize
where
    <V::Bits as GenericVector>::Element: NumCast,
{
    let mut m = 0;
    for i in 0..V::LANES {
        m = m.max(lane_len::<V>(n, i));
    }
    m
}

/// Element index of lane `lane`'s loop sample `k` in a ring of `rows` rows (a power of two)
/// of `lanes` elements, at row `row`: a lane of loop length `n <= rows` reads its sample
/// `k` at the `k`-th next tick, from row `row + k - n` (mod rows).
#[inline(always)]
#[thermite::no_panic]
fn line_slot(rows: usize, row: usize, lanes: usize, n: usize, k: usize, lane: usize) -> usize {
    ((row + (rows - n) + k) & (rows - 1)) * lanes + lane
}

/// [`line_slot`] at `ring`'s current row.
#[inline(always)]
#[thermite::no_panic]
fn slot<V: GenericVector>(ring: &Ring, n: usize, k: usize, i: usize) -> usize {
    line_slot(ring.rows(), ring.row(), V::LANES, n, k, i)
}

/// Loop lengths at or past this many samples (0 Hz, and pitches far below hearing) are
/// replaced by a short line: such a lane has decayed by its first period anyway, and the
/// ring would hold every lane at that length.
const MAX_LOOP: thermite::LargeInt = 16_000_000;

/// Writes uniform noise in -1...1 (lane `i` seeded from `seed + i`) through the one-pole
/// lowpass `lp = (1 - r) noise + r lp` into each lane's line (`r = 0` passes it).
#[thermite::dispatch(V)]
fn fill_lines<V: FloatVectorWithBits>(buf: &mut [V::Element], ring: &Ring, n: V::Bits, seed: u64, r: V)
where
    <V::Bits as GenericVector>::Element: NumCast,
{
    let mut noise = Noise::<V>::seeded(seed);
    let mut lp = V::ZERO;
    for k in 0..max_len::<V>(n) {
        lp = (V::ONE - r).mul_adde(noise.tick(V::ZERO), r * lp);
        for i in 0..V::LANES {
            if k < lane_len::<V>(n, i) {
                buf[slot::<V>(ring, lane_len::<V>(n, i), k, i)] = lp.extractv(i);
            }
        }
    }
}

/// Karplus-Strong plucked string: the loop's output, times a gain
/// per period, plus the input (extra excitation), through a symmetric 3-point FIR
/// (damping, one sample of delay) and a first-order allpass (the fractional part of the
/// period), back into a delay line.
///
/// The line holds `floor(fs / f - 1.2)` samples and the allpass the remaining `0.2 ...
/// 1.2` samples, so the loop is exactly one period. [`excite`](Self::excite) fills the
/// line with zero-mean uniform noise, as fundsp does on reset (fundsp's own random
/// generator differs, so the noise does).
pub struct Pluck<V: FloatVectorWithBits> {
    ring: Ring,
    n: V::Bits,
    gain: V,
    alpha: V,
    beta: V,
    v1: V,
    v2: V,
    eta: V,
    x1: V,
    y1: V,
}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits + TranscendentalMath> Pluck<V>
where
    <V::Bits as GenericVector>::Element: NumCast,
{
    /// A string per lane at `frequency` Hz losing `gain_per_second` (amplitude, e.g.
    /// 0.5) per second, with high-frequency damping in 0...1 (fundsp's `fir3(1 -
    /// damping)`: Nyquist gain `1 - damping`).
    ///
    /// A lane tunes correctly up to `sample_rate / 2.2` (higher pitches hold a one-sample
    /// line). A lane at 0 Hz is an unused voice: a short line that decays at once.
    #[inline(always)]
    pub fn new(sample_rate: V, frequency: V, gain_per_second: V, damping: V) -> Self {
        let epsilon: V = const_splat!(ratio <V::Element>: 1 / 5);
        // The FIR delays one sample, and the line and allpass make up the rest.
        let frequency = frequency.max(V::MIN_POSITIVE);
        let total = sample_rate / frequency - V::ONE;
        let total = total.cmp_lt(const_splat!(int <V::Element>: MAX_LOOP)).select(total, V::TWO);
        let line = (total - epsilon).floor().max(V::ONE);
        // Positive, so the allpass is stable where the line's minimum takes over.
        let d = (total - line).max(epsilon * V::HALF);
        let n = line.cast::<V::Bits>();
        let alpha = (V::TWO - damping) * V::HALF;
        let beta = (V::ONE - alpha) * V::HALF;
        Self {
            ring: Ring::new(max_len::<V>(n).saturating_add(1)),
            n,
            gain: (gain_per_second.ln() / frequency).exp(),
            alpha,
            beta,
            v1: V::ZERO,
            v2: V::ZERO,
            eta: (V::ONE - d) / (V::ONE + d),
            x1: V::ZERO,
            y1: V::ZERO,
        }
    }

    /// Lane `lane`'s delay-line length in samples.
    #[inline(always)]
    pub fn loop_len(&self, lane: usize) -> usize {
        lane_len::<V>(self.n, lane)
    }

    /// Loads lane `lane`'s delay line (`loop_len(lane)` samples, oldest first: the
    /// order the string reads them back) from `samples`.
    #[inline(always)]
    #[may_panic]
    pub fn set_line(&self, buf: &mut [V::Element], lane: usize, samples: &[V::Element]) {
        let n = self.loop_len(lane);
        assert_eq!(samples.len(), n, "one sample per line slot");
        for k in 0..n {
            buf[slot::<V>(&self.ring, n, k, lane)] = samples[k];
        }
    }

    /// Copies lane `lane`'s delay line, as [`set_line`](Self::set_line) takes it.
    #[inline(always)]
    #[may_panic]
    pub fn read_line(&self, buf: &[V::Element], lane: usize, out: &mut [V::Element]) {
        let n = self.loop_len(lane);
        assert_eq!(out.len(), n, "one sample per line slot");
        for k in 0..n {
            out[k] = buf[slot::<V>(&self.ring, n, k, lane)];
        }
    }

    /// Fills each lane's line with uniform noise in -1...1 (lane `i` seeded from
    /// `seed + i`), less its mean. `buf` is this node's buffer.
    #[inline(always)]
    #[may_panic]
    pub fn excite(&self, buf: &mut [V::Element], seed: u64) {
        let ring = &self.ring;
        fill_lines::<V>(buf, ring, self.n, seed, V::ZERO);
        for i in 0..V::LANES {
            let n = lane_len::<V>(self.n, i);
            let mut sum = V::Element::ZERO;
            for k in 0..n {
                sum = sum + buf[slot::<V>(ring, n, k, i)];
            }
            let mean = sum / V::Element::from_int(n as thermite::LargeInt);
            for k in 0..n {
                let s = slot::<V>(ring, n, k, i);
                buf[s] = buf[s] - mean;
            }
        }
    }
}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits> SliceNode<V> for Pluck<V>
where
    <V::Bits as GenericVector>::Element: NumCast,
    V::Bits: VectorIndices<V>,
{
    // The FIR and allpass states recur every sample, with one gather per sample.
    const LATENCY: usize = 8;
    const FMA_OPS: usize = 6;

    #[inline(always)]
    fn buffer_len(&self) -> usize {
        self.ring.buffer_len_for(V::LANES)
    }

    // Checks the buffer once. `tick_unchecked_p` is the form with no panic.
    #[inline(always)]
    #[may_panic]
    fn tick_p<P: Policy>(&mut self, buf: &mut [V::Element], x: V) -> V {
        assert!(buf.len() >= self.ring.buffer_len_for(V::LANES), "buffer shorter than the ring");
        // SAFETY: just checked.
        unsafe { self.tick_unchecked_p::<P>(buf, x) }
    }

    #[inline(always)]
    unsafe fn tick_unchecked_p<P: Policy>(&mut self, buf: &mut [V::Element], x: V) -> V {
        let l = V::LANES;
        // SAFETY: `Ring::indices` masks every row below `rows`, so each index is below
        // `rows * LANES`, which `buf` holds per this function's contract.
        let read: V = unsafe { V::Bits::gather_ptr(buf.as_ptr(), self.ring.indices::<V>(self.n, 0)) };
        let s = read.mul_adde(self.gain, x);
        let s = flush::<V, P>(s);
        let f = self.beta.mul_adde(s + self.v2, self.alpha * self.v1);
        (self.v2, self.v1) = (self.v1, s);
        let y = flush::<V, P>(self.eta.mul_adde(f - self.y1, self.x1));
        (self.x1, self.y1) = (f, y);
        // SAFETY: `buf` holds `buffer_len` elements, so the current row lies inside it
        // (`Ring::row_offset`, proved in thermite-dsp).
        unsafe { y.store_unaligned(buf.as_mut_ptr().add(self.ring.row_offset(l))) };
        self.ring.advance();
        y
    }

    /// Clears the filter states. With the buffer zeroed the string is silent until
    /// excited again.
    #[inline(always)]
    #[may_panic]
    fn reset(&mut self, buf: &mut [V::Element]) {
        buf[..self.ring.buffer_len_for(V::LANES)].fill(V::Element::ZERO);
        self.ring.rewind();
        (self.v1, self.v2, self.x1, self.y1) = (V::ZERO, V::ZERO, V::ZERO, V::ZERO);
    }
}

/// Extended Karplus-Strong string (Jaffe and Smith 1983): the loop writes `rho * allpass((y[m - n] + y[m - n + 1]) / 2)`
/// to `y[m]` and outputs `y[m - n]`.
///
/// The average delays half a sample and the allpass `0.1 ... 1.1` samples, so `n =
/// floor(fs / f + 0.5 - 0.1)` makes the loop exactly one period. `rho = 10^(-3 / (decay
/// f))` takes the fundamental 60 dB down in `decay` seconds.
pub struct KsString<V: FloatVectorWithBits> {
    ring: Ring,
    n: V::Bits,
    c: V,
    rho: V,
    /// `y[m - n]`, the sample the next tick outputs.
    y: V,
    x1: V,
    y1: V,
}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits + TranscendentalMath> KsString<V>
where
    <V::Bits as GenericVector>::Element: NumCast,
{
    /// A string per lane at `frequency` Hz whose fundamental decays 60 dB in `decay`
    /// seconds.
    ///
    /// A lane tunes correctly up to `sample_rate / 1.6` (higher pitches hold a two-sample
    /// line). A lane at 0 Hz is an unused voice: a short line that decays at once.
    #[inline(always)]
    pub fn new(sample_rate: V, frequency: V, decay: V) -> Self {
        let tenth: V = const_splat!(ratio <V::Element>: 1 / 10);
        let frequency = frequency.max(V::MIN_POSITIVE);
        let total = sample_rate / frequency + V::HALF;
        let two_half: V = const_splat!(ratio <V::Element>: 5 / 2);
        let total = total.cmp_lt(const_splat!(int <V::Element>: MAX_LOOP)).select(total, two_half);
        // At least two samples, which the pick comb needs.
        let line = (total - tenth).floor().max(V::TWO);
        // Positive, so the allpass is stable where the line's minimum takes over.
        let d = (total - line).max(tenth * V::HALF);
        let n = line.cast::<V::Bits>();
        let three: V = const_splat!(int <V::Element>: 3);
        Self {
            ring: Ring::new(max_len::<V>(n).saturating_add(2)),
            n,
            c: (V::ONE - d) / (V::ONE + d),
            rho: (-(three * V::LN_10) / (decay * frequency)).exp(),
            y: V::ZERO,
            x1: V::ZERO,
            y1: V::ZERO,
        }
    }

    /// Lane `lane`'s delay-line length in samples.
    #[inline(always)]
    pub fn loop_len(&self, lane: usize) -> usize {
        lane_len::<V>(self.n, lane)
    }

    /// Loads lane `lane`'s delay line (`loop_len(lane)` samples, oldest first: the
    /// order the string outputs them) from `samples`.
    #[inline(always)]
    #[may_panic]
    pub fn set_line(&mut self, buf: &mut [V::Element], lane: usize, samples: &[V::Element]) {
        let n = self.loop_len(lane);
        assert_eq!(samples.len(), n, "one sample per line slot");
        for k in 0..n {
            buf[slot::<V>(&self.ring, n, k, lane)] = samples[k];
        }
        self.y = self.y.insertv(lane, samples[0]);
    }

    /// Copies lane `lane`'s delay line, as [`set_line`](Self::set_line) takes it.
    #[inline(always)]
    #[may_panic]
    pub fn read_line(&self, buf: &[V::Element], lane: usize, out: &mut [V::Element]) {
        let n = self.loop_len(lane);
        assert_eq!(out.len(), n, "one sample per line slot");
        for k in 0..n {
            out[k] = buf[slot::<V>(&self.ring, n, k, lane)];
        }
    }

    /// Plucks every lane: uniform noise (lane `i` seeded from `seed + i`) through a
    /// one-pole lowpass of `bandwidth` Hz (`r = exp(-pi bandwidth / fs)`), then a
    /// pick-position comb `e[k] -= e[k - p]`, `p = round(pick_position n)` clamped to
    /// `1 ... n - 1` (`pick_position` is the pluck point's fraction of the string,
    /// ties round to even). `buf` is this node's buffer.
    #[inline(always)]
    #[may_panic]
    pub fn excite(&mut self, buf: &mut [V::Element], seed: u64, sample_rate: V, pick_position: V, bandwidth: V) {
        let ring = &self.ring;
        fill_lines::<V>(buf, ring, self.n, seed, (-V::PI * bandwidth / sample_rate).exp());
        let pick = (pick_position * self.n.cast::<V>()).round().cast::<V::Bits>();
        let mut y = V::ZERO;
        for i in 0..V::LANES {
            let n = lane_len::<V>(self.n, i);
            let p = lane_len::<V>(pick, i).clamp(1, n - 1);
            for k in (p..n).rev() {
                let (to, from) = (slot::<V>(ring, n, k, i), slot::<V>(ring, n, k - p, i));
                buf[to] = buf[to] - buf[from];
            }
            y = y.insertv(i, buf[slot::<V>(ring, n, 0, i)]);
        }
        self.y = y;
    }
}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits> SliceNode<V> for KsString<V>
where
    <V::Bits as GenericVector>::Element: NumCast,
    V::Bits: VectorIndices<V>,
{
    // The allpass state recurs every sample, with one gather per sample.
    const LATENCY: usize = 8;
    const FMA_OPS: usize = 4;

    #[inline(always)]
    fn buffer_len(&self) -> usize {
        self.ring.buffer_len_for(V::LANES)
    }

    // Checks the buffer once. `tick_unchecked_p` is the form with no panic.
    #[inline(always)]
    #[may_panic]
    fn tick_p<P: Policy>(&mut self, buf: &mut [V::Element], x: V) -> V {
        assert!(buf.len() >= self.ring.buffer_len_for(V::LANES), "buffer shorter than the ring");
        // SAFETY: just checked.
        unsafe { self.tick_unchecked_p::<P>(buf, x) }
    }

    #[inline(always)]
    unsafe fn tick_unchecked_p<P: Policy>(&mut self, buf: &mut [V::Element], _: V) -> V {
        let l = V::LANES;
        // SAFETY: `Ring::indices` masks every row below `rows`, so each index is below
        // `rows * LANES`, which `buf` holds per this function's contract.
        let next: V = unsafe { V::Bits::gather_ptr(buf.as_ptr(), self.ring.indices::<V>(self.n, 1)) };
        let y = self.y;
        let avg = (y + next) * V::HALF;
        let ap = flush::<V, P>(self.c.mul_adde(avg - self.y1, self.x1));
        (self.x1, self.y1) = (avg, ap);
        // SAFETY: `buf` holds `buffer_len` elements, so the current row lies inside it
        // (`Ring::row_offset`, proved in thermite-dsp).
        unsafe { (self.rho * ap).store_unaligned(buf.as_mut_ptr().add(self.ring.row_offset(l))) };
        self.ring.advance();
        self.y = next;
        y
    }

    /// Clears the loop state. With the buffer zeroed the string is silent until
    /// excited again.
    #[inline(always)]
    #[may_panic]
    fn reset(&mut self, buf: &mut [V::Element]) {
        buf[..self.ring.buffer_len_for(V::LANES)].fill(V::Element::ZERO);
        self.ring.rewind();
        (self.y, self.x1, self.y1) = (V::ZERO, V::ZERO, V::ZERO);
    }
}

/// A strummed chord of [`KsString`]s, the anti-flashbang project's cue: string `s`
/// starts at `floor(s * spacing * fs)` samples, all with the same decay, pick point and
/// pluck brightness. Rendered a lane group of strings at a time.
#[derive(Debug, Clone, Copy)]
pub struct Strum<E> {
    /// String frequencies in Hz, in strum order.
    pub strings: [E; 6],
    /// Seconds between consecutive strings.
    pub spacing: E,
    /// Seconds for each fundamental to decay 60 dB.
    pub decay: E,
    /// Pluck point as a fraction of the string length.
    pub pick_position: E,
    /// Pluck brightness: the excitation lowpass bandwidth in Hz.
    pub bandwidth: E,
    /// Seed of the excitation noise. String `s` uses `seed + s`.
    pub seed: u64,
}

#[thermite::no_panic_all]
impl<E: FloatElement> Strum<E> {
    /// Open G major, low to high (98, 123.47, 146.83, 196, 246.94, 392 Hz), 75 ms apart,
    /// 1.5 s decay, picked at 0.13 of the string with a 3 kHz pluck: the anti-flashbang
    /// cue's settings.
    #[inline(always)]
    pub fn g_major() -> Self {
        let hz = |centi| E::from_ratio(centi, 100);
        Self {
            strings: [hz(9800), hz(12347), hz(14683), hz(19600), hz(24694), hz(39200)],
            spacing: const { E::ConstRatio::<75, 1000>::VALUE },
            decay: const { E::ConstRatio::<3, 2>::VALUE },
            pick_position: const { E::ConstRatio::<13, 100>::VALUE },
            bandwidth: const { E::ConstInt::<3000>::VALUE },
            seed: 0,
        }
    }

    /// Samples from the first string's onset to the last string's `decay`, the length
    /// the anti-flashbang cue renders.
    #[inline(always)]
    #[may_panic]
    pub fn len(&self, sample_rate: u32) -> usize
    where
        E: ToPrimitive,
    {
        let fs = E::from_int(sample_rate as thermite::LargeInt);
        let seconds = self.spacing * E::from_int(self.strings.len() as thermite::LargeInt) + self.decay;
        (seconds * fs).to_usize().expect("finite, nonnegative length")
    }
}

/// The lane group of strings `g..g + LANES` (unused lanes repeat string `g`).
#[inline(always)]
fn group<V>(strum: &Strum<V::Element>, fs: V, g: usize) -> (KsString<V>, V::Bits)
where
    V: FloatVectorWithBits + TranscendentalMath,
    <V::Bits as GenericVector>::Element: NumCast,
{
    let mut freq = V::splat(strum.strings[g]);
    let mut index = V::ZERO;
    for i in 0..V::LANES.min(strum.strings.len() - g) {
        freq = freq.insertv(i, strum.strings[g + i]);
        index = index.insertv(i, V::Element::from_int((g + i) as thermite::LargeInt));
    }
    let start = (index * V::splat(strum.spacing) * fs).floor().cast::<V::Bits>();
    (KsString::new(fs, freq, V::splat(strum.decay)), start)
}

/// Buffer elements [`render_strum`] needs: the largest lane group's string buffer.
#[inline(always)]
#[thermite::no_panic]
pub fn strum_buffer_len<V>(strum: &Strum<V::Element>, sample_rate: u32) -> usize
where
    V: FloatVectorWithBits + TranscendentalMath,
    <V::Bits as GenericVector>::Element: NumCast,
    V::Bits: VectorIndices<V>,
{
    let fs = V::splat(V::Element::from_int(sample_rate as thermite::LargeInt));
    let mut len = 0;
    for g in (0..strum.strings.len()).step_by(V::LANES) {
        len = len.max(group::<V>(strum, fs, g).0.buffer_len());
    }
    len
}

/// Adds the strum, mono, into `out` (from the first string's onset), with string memory
/// in `buf` (at least [`strum_buffer_len`] elements, zeroed here).
#[thermite::dispatch(V)]
pub fn render_strum<V>(strum: &Strum<V::Element>, sample_rate: u32, buf: &mut [V::Element], out: &mut [V::Element])
where
    V: FloatVectorWithBits + TranscendentalMath,
    <V::Bits as GenericVector>::Element: NumCast,
    V::Bits: VectorIndices<V>,
{
    let fs = V::splat(V::Element::from_int(sample_rate as thermite::LargeInt));
    let (pick, bandwidth) = (V::splat(strum.pick_position), V::splat(strum.bandwidth));
    // Each output sample sums its strings in descending string order whatever the lane
    // grouping: a later string reaches a given sample at an earlier tick, groups run
    // last first, and lanes high to low. So the render does not depend on the width.
    for g in (0..strum.strings.len()).step_by(V::LANES).rev() {
        let (mut string, start) = group::<V>(strum, fs, g);
        let active = V::LANES.min(strum.strings.len() - g);
        let buf = &mut buf[..string.buffer_len()];
        buf.fill(V::Element::ZERO);
        string.excite(buf, strum.seed.wrapping_add(g as u64), fs, pick, bandwidth);
        let mut lanes = thermite_dsp::node::Borrowed::new(string, buf);
        for t in 0..out.len() {
            let v = lanes.tick(V::ZERO);
            for i in (0..active).rev() {
                let o = t + lane_len::<V>(start, i);
                if o < out.len() {
                    out[o] = out[o] + v.extractv(i);
                }
            }
        }
    }
}
