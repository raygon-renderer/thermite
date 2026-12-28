//! Dynamics processing and metering.

use num_traits::ToPrimitive;
use thermite::generic_array::typenum::U1;
use thermite::math::{TranscendentalMath, TranscendentalMathWithPolicy};
use thermite::math::policy::Policy;
use thermite::prelude::*;

use crate::stream::{last_lane, load_n, store_n};
use limiter_index::LimiterIndex;

mod limiter_index;
use thermite_dsp::follow::AFollow;
use thermite_dsp::scan::AffineScan;
use thermite::math::RealMath;
use thermite_dsp::math::{amp_db_p, db_amp_p, flush, seconds_to_samples};
use thermite_dsp::node::{Node, SliceNode};

/// Fade-in against clicks: multiplies the input by `smooth5(t / duration)` for the first
/// `duration` seconds, then passes it through. 10 ms is a typical duration.
#[derive(Debug, Clone, Copy)]
pub struct Declick<V> {
    t: V,
    duration: V,
    inv_duration: V,
    sample_duration: V,
}

#[thermite::no_panic_all]
impl<V: FloatVector> Declick<V> {
    /// A fade-in of `duration` seconds, starting now.
    #[inline(always)]
    pub fn new(sample_rate: V, duration: V) -> Self {
        Self {
            t: V::ZERO,
            duration,
            inv_duration: V::ONE / duration,
            sample_duration: V::ONE / sample_rate,
        }
    }

    /// Restarts the fade-in.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.t = V::ZERO;
    }
}

#[thermite::no_panic_all]
impl<V: RealMath> Node<V> for Declick<V> {
    // t -> compare, add, blend.
    const LATENCY: usize = 5;
    const FMA_OPS: usize = 7;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        let fading = self.t.cmp_lt(self.duration);
        let gain = (self.t * self.inv_duration).smoothstep::<3>(None);
        self.t = fading.select(self.t + self.sample_duration, self.t);
        fading.select(x * gain, x)
    }

    #[inline(always)]
    fn reset(&mut self) {
        Declick::reset(self);
    }
}

/// Smoothing for a `timescale` in seconds, `(c, 1 - c)` with `c = 0.5^(1 / (timescale
/// sample_rate))`, so a level decays by half in `timescale`.
///
/// `1 - c` comes from `exp_m1` rather than subtracting: `c` is within `1e-4` of 1 for
/// typical timescales, and the subtraction loses that many digits (in f32, 0.11% of the
/// time constant at one second, 48 kHz). Users of `1 - c` update in increment form,
/// `s += (1 - c)(x - s)`, so the steady state is exactly `x` however `c` rounds.
#[inline(always)]
#[thermite::no_panic]
pub(crate) fn smoothing_pair<V: TranscendentalMath>(sample_rate: V, timescale: V) -> (V, V) {
    let rc = -(-(V::LN_2 / (timescale * sample_rate))).exp_m1();
    (V::ONE - rc, rc)
}

/// Peak meter, `s = max(s c, |x|)`. Outputs the level.
#[derive(Debug, Clone, Copy)]
pub struct PeakMeter<V> {
    smoothing: V,
    state: V,
}

#[thermite::no_panic_all]
impl<V: TranscendentalMath> PeakMeter<V> {
    /// A meter whose held peak decays by half every `timescale` seconds, at sample rate
    /// `sample_rate` Hz.
    #[inline(always)]
    pub fn new(sample_rate: V, timescale: V) -> Self {
        Self {
            smoothing: smoothing_pair(sample_rate, timescale).0,
            state: V::ZERO,
        }
    }

    /// [`new`](Self::new) with one sample rate (Hz) and timescale (seconds) for every
    /// lane.
    #[inline(always)]
    pub fn splat(sample_rate: V::Element, timescale: V::Element) -> Self {
        Self::new(V::splat(sample_rate), V::splat(timescale))
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> PeakMeter<V> {
    /// Current level.
    #[inline(always)]
    pub fn level(&self) -> V {
        self.state
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> Node<V> for PeakMeter<V> {
    // state -> mul -> max.
    const LATENCY: usize = 4;
    const FMA_OPS: usize = 1;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        self.state = flush::<V, P>((self.state * self.smoothing).max(x.abs()));
        self.state
    }

    #[inline(always)]
    fn reset(&mut self) {
        self.state = V::ZERO;
    }
}

/// RMS meter, `s = s c + x^2 (1 - c)`, computed as `s += (1 - c)(x^2 - s)`. Outputs
/// `sqrt(s)`.
#[derive(Debug, Clone, Copy)]
pub struct RmsMeter<V> {
    rsmoothing: V,
    state: V,
}

#[thermite::no_panic_all]
impl<V: TranscendentalMath> RmsMeter<V> {
    /// A meter whose mean square settles with a half-life of `timescale` seconds, at
    /// sample rate `sample_rate` Hz.
    #[inline(always)]
    pub fn new(sample_rate: V, timescale: V) -> Self {
        Self {
            rsmoothing: smoothing_pair(sample_rate, timescale).1,
            state: V::ZERO,
        }
    }

    /// [`new`](Self::new) with one sample rate (Hz) and timescale (seconds) for every
    /// lane.
    #[inline(always)]
    pub fn splat(sample_rate: V::Element, timescale: V::Element) -> Self {
        Self::new(V::splat(sample_rate), V::splat(timescale))
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> RmsMeter<V> {
    /// Current level.
    #[inline(always)]
    pub fn level(&self) -> V {
        self.state.sqrt()
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> Node<V> for RmsMeter<V> {
    // state -> sub -> FMA.
    const LATENCY: usize = 7;
    const FMA_OPS: usize = 2;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        self.state = flush::<V, P>(self.rsmoothing.mul_adde(x * x - self.state, self.state));
        self.state.sqrt()
    }

    #[inline(always)]
    fn reset(&mut self) {
        self.state = V::ZERO;
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector<Lanes = U1>> RmsMeter<V> {
    /// One stream through this single meter with time in lanes: `io` in place (signal in,
    /// level out, any length), `W::LANES` consecutive samples per vector. Calls and ticks
    /// may alternate.
    ///
    /// The mean square `$s_t = s_{t-1} + (1 - c)(x_t^2 - s_{t-1})$` is linear in `$x^2$`,
    /// so a block is an [`AffineScan`] (delta form, `$a - 1 = -(1 - c)$`, which keeps a
    /// long time constant's small `$1 - c$` exact, see W. D. Hillis and G. L. Steele, "Data
    /// parallel algorithms", CACM 29(12), 1986). It agrees with ticking sample by sample
    /// up to rounding.
    #[inline(always)]
    pub fn process_stream_p<W: FloatVector<Element = V::Element>, P: Policy>(&mut self, io: &mut [V::Element]) {
        rms_stream::<V, W, P>(self, io);
    }

    /// [`process_stream_p`](Self::process_stream_p) under the default policy.
    #[inline(always)]
    pub fn process_stream<W: FloatVector<Element = V::Element>>(&mut self, io: &mut [V::Element]) {
        rms_stream::<V, W, crate::policy::DefaultAudioPolicy>(self, io);
    }
}

#[thermite::dispatch(W, outline)]
#[thermite::no_panic]
fn rms_stream<V: FloatVector<Lanes = U1>, W: FloatVector<Element = V::Element>, P: Policy>(
    m: &mut RmsMeter<V>,
    io: &mut [V::Element],
) {
    let rc = m.rsmoothing.extractv(0);
    let (scan, c) = (AffineScan::<W>::new(-rc), W::splat(rc));
    let mut s = m.state.extractv(0);
    let mut i = 0;
    while i < io.len() {
        let n = W::LANES.min(io.len() - i);
        // SAFETY: `i + n <= io.len()`.
        unsafe {
            let x = load_n::<W>(io.as_ptr().add(i), n);
            let st = flush::<W, P>(scan.scan(c * (x * x), s));
            s = last_lane(st, n);
            store_n(st.sqrt(), io.as_mut_ptr().add(i), n);
        }
        i += n;
    }
    m.state = V::splat(s);
}

/// Look-ahead limiter for one bus whose channels are the lanes
/// (linked: every lane gets the same gain, from the loudest).
///
/// The input is delayed by the look-ahead of `L` samples while a segment tree tracks
/// the peak of the window, from the sample going out to the newest (`L + 1` samples). An attack/release follower (at 0.4 times the attack and
/// release times) chases `max(1, 1.1 peak)` and the delayed frame is
/// divided by it. The 10% headroom and the follower converging within the look-ahead
/// keep peaks down, with no hard clip. Silent while the first `L` samples fill.
///
/// Memory: `L` frames plus the tree, in a caller's buffer ([`SliceNode`]).
pub struct Limiter<V> {
    follower: AFollow<V>,
    /// Frame cursor and tree layout; the unchecked accesses trust it.
    window: LimiterIndex,
    filled: usize,
}

#[thermite::no_panic_all]
impl<V: TranscendentalMath> Limiter<V> {
    /// A limiter looking `lookahead` samples ahead (at least 1, at most `2^(BITS - 2)`,
    /// typically `round(attack_time * sample_rate)`), with attack and release times in
    /// seconds.
    #[inline(always)]
    pub fn new(sample_rate: V, lookahead: usize, attack_time: V, release_time: V) -> Self {
        let scale: V = thermite::const_splat!(ratio <V::Element>: 4 / 10);
        Self {
            follower: AFollow::new(sample_rate, attack_time * scale, release_time * scale),
            window: LimiterIndex::new(lookahead),
            filled: 0,
        }
    }

    /// A limiter at `sample_rate` Hz with attack and release times in seconds, looking
    /// ahead the attack time ([`seconds_to_samples`]`(attack_time, sample_rate)`, at
    /// least 1).
    #[inline(always)]
    #[may_panic]
    pub fn from_attack(sample_rate: V::Element, attack_time: V::Element, release_time: V::Element) -> Self
    where
        V::Element: ToPrimitive,
    {
        let lookahead = seconds_to_samples(attack_time, sample_rate);
        Self::new(
            V::splat(sample_rate),
            lookahead,
            V::splat(attack_time),
            V::splat(release_time),
        )
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> Limiter<V> {
    /// Sets the current frame's leaf and updates its ancestors, then returns the window
    /// peak at the root.
    ///
    /// # Safety
    ///
    /// `tree` points at `window.tree_len()` elements. Every node touched is then inside
    /// the tree: the walk starts at `leaf` and moves only through `sibling` and
    /// `parent`, which keep a node inside it (proved in `limiter_index`).
    #[inline(always)]
    unsafe fn set_peak(tree: *mut V::Element, window: &LimiterIndex, value: V::Element) -> V::Element {
        let mut i = window.leaf();
        // SAFETY: per this function's contract.
        unsafe {
            *tree.add(i) = value;
            while i > 1 {
                let (a, b) = (*tree.add(i), *tree.add(window.sibling(i)));
                i = window.parent(i);
                *tree.add(i) = if b > a { b } else { a };
            }
            *tree.add(1)
        }
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> SliceNode<V> for Limiter<V> {
    const LATENCY: usize = 40;
    const FMA_OPS: usize = 12;

    #[inline(always)]
    fn buffer_len(&self) -> usize {
        self.window.buffer_len_for(V::LANES)
    }

    // Checks the buffer once. `tick_unchecked_p` is the form with no panic.
    #[inline(always)]
    #[may_panic]
    fn tick_p<P: Policy>(&mut self, buf: &mut [V::Element], x: V) -> V {
        assert!(
            buf.len() >= SliceNode::<V>::buffer_len(self),
            "buffer shorter than the frames and tree"
        );
        // SAFETY: just checked.
        unsafe { self.tick_unchecked_p::<P>(buf, x) }
    }

    #[inline(always)]
    unsafe fn tick_unchecked_p<P: Policy>(&mut self, buf: &mut [V::Element], x: V) -> V {
        let l = V::LANES;
        let p = buf.as_mut_ptr();
        // SAFETY: `buf` holds `buffer_len` elements, which therefore did not saturate (no
        // buffer holds `usize::MAX` of them): the frames, then `tree_len` tree elements
        // from `tree_offset` (proved in `limiter_index`).
        let (held, peak) = unsafe {
            let tree = p.add(self.window.tree_offset(l));
            // The new leaf replaces the sample going out, so the root is read first.
            let held = *tree.add(1);
            (held, Self::set_peak(tree, &self.window, x.abs().max_element()))
        };
        // SAFETY: as above, the current frame is inside the frames.
        let slot = unsafe { p.add(self.window.frame_offset(l)) };

        let length = self.window.length();
        let out = if self.filled < length {
            // SAFETY: `slot` is a whole frame of `buf`.
            unsafe { x.store_unaligned(slot) };
            self.filled += 1;
            if self.filled == length {
                // Full: start following from the window's peak.
                self.follower.set_value(V::splat(peak));
            }
            V::ZERO
        } else {
            // SAFETY: `slot` is a whole frame of `buf`.
            let delayed = unsafe { V::load_unaligned(slot) };
            unsafe { x.store_unaligned(slot) };
            let peak = if held > peak { held } else { peak };
            let headroom: V = thermite::const_splat!(ratio <V::Element>: 11 / 10);
            let limit = self.follower.tick_p::<P>((V::splat(peak) * headroom).max(V::ONE));
            delayed / limit
        };
        self.window.advance();
        out
    }

    #[inline(always)]
    #[may_panic]
    fn reset(&mut self, buf: &mut [V::Element]) {
        buf[..SliceNode::<V>::buffer_len(self)].fill(V::Element::ZERO);
        self.follower.reset();
        self.window.rewind();
        self.filled = 0;
    }
}

/// Where a [`Compressor`] measures the level it reacts to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Topology {
    /// The input (feed-forward).
    FeedForward,
    /// The previous output sample (feedback). The gain computer runs on the
    /// compressed level, with its slope inverted so the static curve is still `ratio`.
    Feedback,
}

/// Which level each lane of a [`Compressor`] reacts to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Link {
    /// Every lane follows its own level (independent voices).
    Independent,
    /// Every lane follows the loudest lane (the channels of one bus get one gain).
    Max,
}

/// Compressor: a soft-knee gain computer in decibels and a branching attack/release
/// smoother on the gain reduction (the log-domain, "smooth branching" design of
/// Giannoulis, Massberg and Reiss, "Digital Dynamic Range Compressor Design - A
/// Tutorial and Analysis", JAES 60(6), 2012).
///
/// With the detector level `L` in dB, threshold `T`, knee width `W` and ratio `R`, the
/// static gain reduction is
///
/// ```math
/// G(L) = \left(\frac{1}{R} - 1\right) \begin{cases}
///   0 & 2 (L - T) < -W \
///   \frac{(L - T + W/2)^2}{2 W} & 2 |L - T| \le W \
///   L - T & 2 (L - T) > W
/// \end{cases}
/// ```
///
/// smoothed by `$g \mathrel{+}= \alpha (G - g)$` with the attack rate `$\alpha$` while the
/// reduction deepens and the release rate while it recovers, `$\alpha = 1 - e^{-1 / (\tau
/// f_s)}$`. The output is `$x \cdot 10^{g / 20}$` times the make-up gain.
///
/// [`Topology::Feedback`] measures the previous output instead and uses the slope `1 -
/// R` on it, which gives the same static ratio above the knee (the output level `y`
/// solves `$y - T = (1 - R)(y - T) + x - T$`, so `$y - T = (x - T) / R$`). The loop is
/// stable while `$\alpha_{attack} R < 2$`. The knee shape differs from feed-forward.
///
/// Feed-forward accepts any ratio: `R < 0` is negative compression, the output
/// falling as the input rises past the knee (`$1/R - 1 < -1$` dB per dB, so `R = -1` takes
/// 1 dB off the output for every dB the input climbs). Feedback needs `R >= 1`.
///
/// [`tick_key_p`](Self::tick_key_p) measures a separate key signal (side-chain).
#[derive(Debug, Clone, Copy)]
pub struct Compressor<V> {
    threshold: V,
    knee: V,
    half_knee: V,
    inv_2knee: V,
    slope: V,
    attack: V,
    release: V,
    makeup: V,
    reduction: V,
    previous: V,
    topology: Topology,
    link: Link,
}

#[thermite::no_panic_all]
impl<V: TranscendentalMath> Compressor<V> {
    /// A compressor at `sample_rate` Hz: `threshold` and `knee` width in dB, `ratio`
    /// (`>= 1`), attack and release time constants in seconds, no make-up gain.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub fn new(
        sample_rate: V,
        threshold: V,
        ratio: V,
        knee: V,
        attack: V,
        release: V,
        topology: Topology,
        link: Link,
    ) -> Self {
        let mut c = Self {
            threshold,
            knee: V::ZERO,
            half_knee: V::ZERO,
            inv_2knee: V::ZERO,
            slope: V::ZERO,
            attack: V::ZERO,
            release: V::ZERO,
            makeup: V::ONE,
            reduction: V::ZERO,
            previous: V::ZERO,
            topology,
            link,
        };
        c.set_curve(threshold, ratio, knee);
        c.set_times(sample_rate, attack, release);
        c
    }

    /// Changes the attack and release time constants (seconds), keeping the state.
    #[inline(always)]
    pub fn set_times(&mut self, sample_rate: V, attack: V, release: V) {
        self.attack = -(-(V::ONE / (attack * sample_rate))).exp_m1();
        self.release = -(-(V::ONE / (release * sample_rate))).exp_m1();
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> Compressor<V> {
    /// Changes the threshold (dB), ratio and knee width (dB), keeping the state.
    #[inline(always)]
    pub fn set_curve(&mut self, threshold: V, ratio: V, knee: V) {
        self.threshold = threshold;
        self.knee = knee;
        self.half_knee = knee * V::HALF;
        let wide = knee.cmp_gt(V::ZERO);
        self.inv_2knee = wide.select(V::HALF / knee, V::ZERO);
        self.slope = match self.topology {
            Topology::FeedForward => V::ONE / ratio - V::ONE,
            Topology::Feedback => V::ONE - ratio,
        };
    }

    /// Sets the make-up gain (amplitude) applied after the reduction.
    #[inline(always)]
    pub fn set_makeup(&mut self, gain: V) {
        self.makeup = gain;
    }

    /// The current smoothed gain reduction in dB (`<= 0`).
    #[inline(always)]
    pub fn reduction(&self) -> V {
        self.reduction
    }

    /// The static gain reduction (dB) at detector level `level` (dB).
    #[inline(always)]
    pub fn static_reduction(&self, level: V) -> V {
        let over = level - self.threshold;
        let k = (over + self.half_knee).max(V::ZERO).min(self.knee);
        let above = (over - self.half_knee).max(V::ZERO);
        self.slope * (k * k).mul_adde(self.inv_2knee, above)
    }
}

#[thermite::no_panic_all]
impl<V: TranscendentalMathWithPolicy> Compressor<V> {
    /// One sample of `x`, compressed by the level of a separate key (side-chain)
    /// signal: filter the key to make the detector frequency dependent (a high-pass
    /// key lets the bass through uncompressed), or feed another signal to duck under
    /// it. [`tick_p`](Node::tick_p) is this with `key = x`. With
    /// [`Topology::Feedback`] the detector sees the key times the previous gain.
    #[inline(always)]
    pub fn tick_key_p<P: Policy>(&mut self, x: V, key: V) -> V {
        let detect = match self.topology {
            Topology::FeedForward => key,
            Topology::Feedback => self.previous,
        };
        let mut level = detect.abs();
        if self.link == Link::Max {
            level = V::splat(level.max_element());
        }
        let target = self.static_reduction(amp_db_p::<V, P>(level));
        let rate = target.cmp_lt(self.reduction).select(self.attack, self.release);
        self.reduction = flush::<V, P>(rate.mul_adde(target - self.reduction, self.reduction));
        let gain = db_amp_p::<V, P>(self.reduction);
        self.previous = key * gain;
        x * gain * self.makeup
    }
}

#[thermite::no_panic_all]
impl<V: TranscendentalMathWithPolicy> Node<V> for Compressor<V> {
    // reduction -> blend -> FMA. The feedback topology adds a log and an exp.
    const LATENCY: usize = 40;
    const FMA_OPS: usize = 40;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        self.tick_key_p::<P>(x, x)
    }

    #[inline(always)]
    fn reset(&mut self) {
        self.reduction = V::ZERO;
        self.previous = V::ZERO;
    }
}
