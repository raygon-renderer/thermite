//! Modulated delay lines: chorus, flanger, vibrato and doubling.

use num_traits::{NumCast, ToPrimitive};
use thermite::element::FloatElement;
use thermite::math::TranscendentalMathWithPolicy;
use thermite::math::policy::Policy;
use thermite::prelude::*;

use super::{Lfo, LfoShape};
use thermite_dsp::delay::LaneRing;
use thermite_dsp::math::{count, flush, seconds_to_samples_ceil};
use thermite_dsp::node::SliceNode;

/// Where a [`Chorus`] takes its feedback from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FeedbackTap {
    /// A fixed tap at the nominal delay, so the modulated signal is not fed back
    /// (Dattorro's chorus: the feedback path stays a fixed comb).
    Center,
    /// The first modulated tap (the classic flanger: the comb's teeth sweep with the
    /// delay).
    Modulated,
}

/// Modulated delay line with `T` taps, after J. Dattorro, "Effect Design, Part 2: Delay-Line
/// Modulation and Chorus" (JAES 45(10), 1997): the line input is `$x_h = x + f\, d_c$`
/// and the output `$y = b\, x_h + \frac{w}{T} \sum_t d_t$`, with `b` the blend, `w` the
/// feedforward gain, `f` the feedback gain, `d_c` the feedback tap and `d_t` tap `t` read
/// at `center + width * lfo_t` samples.
///
/// Tap `t`'s LFO runs `t / T` of a cycle after tap 0's, so `T > 1` is a multi-voice chorus.
/// Reads are Catmull-Rom cubic. Dattorro's settings (blend, feedforward, feedback):
///
/// | Effect | `b` | `w` | `f` | Delay (ms) |
/// |---|---|---|---|---|
/// | vibrato | 0 | 1 | 0 | 0 to 5 |
/// | flanger | 0.7071 | 0.7071 | -0.7071 | 1 to 10 |
/// | chorus | 1 | 0.7071 | 0 | 1 to 30, nominal 5 |
/// | white chorus | 0.7071 | 1 | 0.7071 | |
/// | doubling | 1 | 0.7071 | 0 | 10 to 100 |
///
/// A sine LFO gives a smoothly varying pitch, and a triangle gives a pitch that jumps
/// between two values. Lanes are independent instances (offset the LFO phase per lane for
/// stereo, Dattorro's 90 degrees between left and right). Every delay must stay at least
/// 2 samples.
#[derive(Debug, Clone, Copy)]
pub struct Chorus<V, const T: usize> {
    ring: LaneRing,
    lfo: Lfo<V>,
    /// Nominal delay per lane, in samples.
    pub center: V,
    /// Modulation depth per lane, in samples (the delay swings `center +- width`).
    pub width: V,
    /// Gain of the line input in the output, `b`.
    pub blend: V,
    /// Gain of the taps' mean in the output, `w`.
    pub feedforward: V,
    /// Feedback gain, `f` (`|f| < 1`).
    pub feedback: V,
    /// Where the feedback comes from.
    pub feedback_tap: FeedbackTap,
    lo: V,
    hi: V,
    inv_taps: V,
}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits + TranscendentalMathWithPolicy, const T: usize> Chorus<V, T> {
    /// A line reaching `max_samples` back, LFO at `rate` Hz with initial phase `phase`
    /// cycles, nominal delay `center` and depth `width` (samples), gains as Dattorro's
    /// table.
    ///
    /// # Panics
    ///
    /// If `T` is 0.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    #[may_panic]
    pub fn new(
        sample_rate: V,
        max_samples: usize,
        rate: V,
        phase: V,
        shape: LfoShape,
        center: V,
        width: V,
        blend: V,
        feedforward: V,
        feedback: V,
    ) -> Self {
        assert!(T > 0, "at least one tap");
        let (ring, max_samples) = LaneRing::for_delay(max_samples, 3, 4);
        Self {
            ring,
            lfo: Lfo::new(sample_rate, rate, phase, shape),
            center,
            width,
            blend,
            feedforward,
            feedback,
            feedback_tap: FeedbackTap::Center,
            lo: V::TWO,
            hi: count(max_samples),
            inv_taps: V::ONE / count::<V>(T),
        }
    }

    /// Dattorro's chorus on `T` taps: 5 ms nominal, `depth_ms` swing, LFO at `rate` Hz,
    /// blend 1, feedforward 0.7071, no feedback.
    #[inline(always)]
    #[may_panic]
    pub fn standard(sample_rate: V::Element, rate: V::Element, depth_ms: V::Element) -> Self
    where
        V::Element: ToPrimitive,
    {
        let per_ms = sample_rate / <V::Element as FloatElement>::from_int(1000);
        let five = <V::Element as FloatElement>::from_int(5);
        let max = seconds_to_samples_ceil(
            (five + depth_ms) / <V::Element as FloatElement>::from_int(1000),
            sample_rate,
        ) + 2;
        Self::new(
            V::splat(sample_rate),
            max,
            V::splat(rate),
            V::ZERO,
            LfoShape::Sine,
            V::splat(five * per_ms),
            V::splat(depth_ms * per_ms),
            V::ONE,
            V::FRAC_1_SQRT_2,
            V::ZERO,
        )
    }

    /// Dattorro's flanger: delay sweeping `min_ms...max_ms` at `rate` Hz, blend and
    /// feedforward 0.7071, feedback `feedback` from the modulated tap.
    #[inline(always)]
    #[may_panic]
    pub fn flanger(
        sample_rate: V::Element,
        rate: V::Element,
        min_ms: V::Element,
        max_ms: V::Element,
        feedback: V::Element,
    ) -> Self
    where
        V::Element: ToPrimitive,
    {
        let k = sample_rate / <V::Element as FloatElement>::from_int(1000);
        let half = const { <V::Element as FloatElement>::ConstRatio::<1, 2>::VALUE };
        let max = seconds_to_samples_ceil(max_ms / <V::Element as FloatElement>::from_int(1000), sample_rate) + 2;
        let mut f = Self::new(
            V::splat(sample_rate),
            max,
            V::splat(rate),
            V::ZERO,
            LfoShape::Sine,
            V::splat((min_ms + max_ms) * half * k),
            V::splat((max_ms - min_ms) * half * k),
            V::FRAC_1_SQRT_2,
            V::FRAC_1_SQRT_2,
            V::splat(feedback),
        );
        f.feedback_tap = FeedbackTap::Modulated;
        f
    }

    /// Moves the LFO to `rate` Hz, keeping its phase.
    #[inline(always)]
    pub fn set_rate(&mut self, sample_rate: V, rate: V) {
        self.lfo.set_rate(sample_rate, rate);
    }

    /// Delay of tap `t` at LFO value `l`, clamped to the line.
    #[inline(always)]
    fn delay(&self, l: V) -> V {
        self.width.mul_adde(l, self.center).max(self.lo).min(self.hi)
    }

    /// Cubic read `d` samples before the sample about to be written (`d >= 2`).
    ///
    /// # Safety
    ///
    /// `buf` holds the ring (`ring.len()` elements).
    #[inline(always)]
    unsafe fn read(&self, buf: &[V::Element], d: V) -> V
    where
        <V::Bits as GenericVector>::Element: NumCast,
    {
        let tap = d - V::ONE;
        let floor = tap.floor();
        // SAFETY: per this function's contract.
        unsafe { self.ring.cubic::<V>(buf, floor.cast::<V::Bits>(), tap - floor) }
    }
}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits + TranscendentalMathWithPolicy, const T: usize> SliceNode<V> for Chorus<V, T>
where
    <V::Bits as GenericVector>::Element: NumCast,
    V::Bits: VectorIndices<V>,
{
    // Feedback: read -> add -> write. The ring index is the only other recurrence.
    const LATENCY: usize = 12;
    const FMA_OPS: usize = 18 * T + 4;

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
        let phase = self.lfo.advance();
        let mut wet = V::ZERO;
        let mut first = V::ZERO;
        thermite::__unroll_small!(const for t < T {
            let offset = count::<V>(t) * self.inv_taps;
            let d = self.delay(self.lfo.shape_at::<P>(phase + offset));
            // SAFETY: `buf` holds the ring, per this function's contract.
            let y = unsafe { self.read(buf, d) };
            if t == 0 {
                first = y;
            }
            wet += y;
        });
        let fb = match self.feedback_tap {
            // SAFETY: as above.
            FeedbackTap::Center => unsafe { self.read(buf, self.center.max(self.lo).min(self.hi)) },
            FeedbackTap::Modulated => first,
        };
        let xh = flush::<V, P>(self.feedback.mul_adde(fb, x));
        // SAFETY: as above.
        unsafe { self.ring.push_unchecked::<V>(buf, xh) };
        self.blend.mul_adde(xh, self.feedforward * self.inv_taps * wet)
    }

    #[inline(always)]
    #[may_panic]
    fn reset(&mut self, buf: &mut [V::Element]) {
        buf[..self.ring.len::<V>()].fill(V::Element::ZERO);
        self.ring.reset();
        self.lfo.reset();
    }
}
