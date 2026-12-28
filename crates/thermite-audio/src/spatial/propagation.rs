//! Propagation delay per voice: time of flight and Doppler from one delay line.
//!
//! A source at distance `r(t)` is heard as its signal from `r / c` seconds ago, so reading
//! a delay line at `$D(n) = r(n) f_s / c$` samples gives the time of flight, and, as `D`
//! moves, the Doppler shift: the read position advances `$1 - dD/dn$` samples per
//! sample, a pitch ratio of `$1 - v_r / c$` (range rate `v_r`, positive receding). That
//! is the moving-source ratio `$\frac{c}{c + v_r}$` to first order in `v_r / c`, and
//! the delay line also gives the time of flight (libspatialaudio's
//! `AmbisonicEncoderDist` renders distance the same way, with a linearly interpolated
//! delay of `r / c`).
//!
//! [`Propagation`] is that delay line for one voice per lane: block-rate targets
//! ([`set_target`](Propagation::set_target), e.g. from
//! [`delay_samples`](super::distance::delay_samples)), a per-sample linear ramp, a slew
//! limit, and a crossfade for teleports. [`doppler_ratio`] is the pitch-only form for
//! synthesized voices that skip the delay line.

use num_traits::NumCast;
use thermite::element::FloatElement;
use thermite::math::policy::Policy;
use thermite::math::{ScalarMath, TranscendentalMath};
use thermite::prelude::*;

use thermite_dsp::delay::LaneRing;
use thermite_dsp::node::SliceNode;

/// Pitch ratio `$\frac{c}{c + v_r}$` heard from a source moving at range rate `range_rate`
/// (m/s, positive receding) for speed of sound `speed`: multiply a synthesized voice's
/// frequencies by it for Doppler without a delay line (no time of flight). The range
/// rate is typically a finite difference of the distance per block. Requires
/// `range_rate > -speed`: clamp supersonic approaches first.
#[inline(always)]
#[thermite::no_panic]
pub fn doppler_ratio<V: FloatVector>(range_rate: V, speed: V::Element) -> V {
    let c = V::splat(speed);
    c / (c + range_rate)
}

/// [`doppler_ratio`] exaggerated by `scale` (`k` below): `$\frac{c}{c + k v_r}$`, as if the source
/// moved `scale` times faster (games commonly exaggerate Doppler). `scale = 1` is
/// physical, 0 removes it. Requires `scale range_rate > -speed`.
#[inline(always)]
#[thermite::no_panic]
pub fn doppler_ratio_scaled<V: FloatVector>(range_rate: V, speed: V::Element, scale: V::Element) -> V {
    let c = V::splat(speed);
    c / V::splat(scale).mul_adde(range_rate, c)
}

/// How [`DopplerScale`] exaggerates the delay-line Doppler. Pitch follows the slope of
/// the delay (`1 - dD/dn`), so scaling the pitch shift means scaling how fast the delay
/// moves. For steady motion that necessarily scales the delay itself.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DopplerMode<E> {
    /// `D' = scale D`: exactly `scale` times the slope, so `1 - scale dD/dn` (a speed of
    /// sound `c / scale` for propagation). Time of flight is also `scale` times longer,
    /// and the delay line must hold `scale` times the samples.
    Uniform {
        /// Exaggeration factor, 1 for physical Doppler.
        scale: E,
    },
    /// `$D' = D + (k - 1) R \tanh(D / R)$` with `k = scale` and `R = radius` in samples
    /// (`metres rate / c`): a fixed warp of delay against distance, so the pitch depends
    /// only on where the source is and how it moves, never on its history. The slope
    ///
    /// ```math
    /// \frac{dD'}{dD} = 1 + \frac{k - 1}{\cosh^2(D / R)}
    /// ```
    ///
    /// is `k` at the listener and falls to 1 (true Doppler) a few `R` away, so close
    /// passes are exaggerated and far motion is not. The time-of-flight error is below
    /// `(k - 1) R` everywhere.
    Near {
        /// Exaggeration factor at the listener, 1 for physical Doppler.
        scale: E,
        /// Radius of the warp in samples of delay.
        radius: E,
    },
}

/// Per-lane Doppler exaggeration for [`Propagation`]: maps each block's true target
/// delay (samples, e.g. from [`delay_samples`](super::distance::delay_samples)) to the
/// delay to feed [`set_target`](Propagation::set_target) (and to
/// [`snap_lane`](Propagation::snap_lane) a new voice to). Stateless and block rate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DopplerScale<E> {
    mode: DopplerMode<E>,
}

#[thermite::no_panic_all]
impl<E: FloatElement + ScalarMath> DopplerScale<E> {
    /// Exaggeration by `mode`.
    #[inline(always)]
    pub fn new(mode: DopplerMode<E>) -> Self {
        Self { mode }
    }

    /// Physical Doppler (no exaggeration).
    #[inline(always)]
    pub fn physical() -> Self {
        Self::uniform(E::ONE)
    }

    /// [`DopplerMode::Uniform`]: `scale` times the Doppler at every distance.
    #[inline(always)]
    pub fn uniform(scale: E) -> Self {
        Self::new(DopplerMode::Uniform { scale })
    }

    /// [`DopplerMode::Near`] with the radius in metres: `scale` times the Doppler within
    /// about `metres` of the listener, true Doppler beyond, for sample rate `rate` and
    /// speed of sound `speed` (m/s, e.g. [`speed_of_sound`](super::distance::speed_of_sound)).
    #[inline(always)]
    pub fn near(scale: E, metres: E, rate: E, speed: E) -> Self {
        Self::new(DopplerMode::Near {
            scale,
            radius: metres * rate / speed,
        })
    }

    /// The delay to use for true delay `delay` (one value: a new voice's snap).
    #[inline(always)]
    pub fn delay_scalar(&self, delay: E) -> E {
        match self.mode {
            DopplerMode::Uniform { scale } => scale * delay,
            DopplerMode::Near { scale, radius } => (scale - E::ONE) * radius * (delay / radius).scalar_tanh() + delay,
        }
    }

    /// [`delay_scalar`](Self::delay_scalar) for one delay per lane.
    #[inline(always)]
    pub fn delay<V>(&self, delay: V) -> V
    where
        V: TranscendentalMath<Element = E>,
    {
        match self.mode {
            DopplerMode::Uniform { scale } => V::splat(scale) * delay,
            DopplerMode::Near { scale, radius } => {
                let r = V::splat(radius);
                (V::splat(scale - E::ONE) * r).mul_adde((delay / r).tanh(), delay)
            }
        }
    }

    /// The largest delay this mode produces for true delays up to `max` (delay-line size).
    #[inline(always)]
    pub fn max_delay(&self, max: E) -> E {
        let d = self.delay_scalar(max);
        if d > max { d } else { max }
    }
}

/// Propagation delay line, one voice per lane: writes the voice's dry signal and reads
/// it back `delay` samples later (Catmull-Rom cubic, as [`Tap`](thermite_dsp::delay::Tap)).
///
/// Per block, [`set_target`](Self::set_target) gives each lane its delay at the block's
/// end (`r fs / c`), and the following `frames` ticks move the delay linearly to it (a
/// per-block step would be a pitch step at the block rate). Per lane:
///
/// - **Slew limit**: the ramp's slope is clamped to `|dD/dn| <= max_slew` (pitch ratio
///   within `1 +- max_slew`). A lane that cannot reach its target in one block glides at
///   that slope and continues next block. This also catches supersonic approaches,
///   whose read pointer would otherwise run backwards.
/// - **Teleport**: when the target is more than `teleport` samples from the current
///   delay, the lane does not glide (that would be a long pitch sweep). For one block
///   it reads twice, the old delay and the new one, each held, and crossfades linearly
///   from old to new. Afterwards it reads at the new delay. Both reads are the same
///   continuous signal, so the output never jumps: a sample-to-sample change is at most
///   the signal's own change plus `|old - new| / frames`. A gain fade out and in instead
///   would leave a dip of silence at every teleport. The two reads cost only the
///   blocks in which some lane teleports.
///
/// Choose `teleport` above `max_slew` times the block length, so a source moving at
/// the slew limit glides rather than teleporting every block. A fixed distance cannot
/// tell a fast source from a jump, though. [`set_target_with`](Self::set_target_with)
/// takes the decision from the motion instead (a [`Smoother`](super::motion::Smoother)
/// judges a jump against the source's velocity).
///
/// Precision: the delay is kept as an integer part and a small offset from it (the
/// block-start fraction plus `j` steps), so the fractional read position keeps full
/// precision at long delays in `f32` (a 300 m path is about 42 000 samples, where a
/// plain `f32` delay would resolve only 1/256 of a sample).
///
/// Memory: a caller's slice of [`buffer_len`](SliceNode::buffer_len) elements, one
/// history per lane, so each read is one load per lane (wrap it with [`Borrowed`](thermite_dsp::node::Borrowed) or
/// [`Owned`](thermite_dsp::node::Owned) for a [`Node`](thermite_dsp::node::Node)). When a lane gets a
/// new voice, [`clear_lane`](Self::clear_lane) its history and
/// [`snap_lane`](Self::snap_lane) its delay, so it does not replay the old voice.
#[derive(Debug, Clone, Copy)]
pub struct Propagation<V> {
    ring: LaneRing,
    /// Integer part of the delay at the block start (an integer-valued float).
    base: V,
    /// Fractional part at the block start, in `[0, 1)`.
    frac: V,
    /// Delay change per sample during the current block.
    step: V,
    /// Samples into the current block (1 at the first tick), held at the block length.
    j: V,
    left: usize,
    /// The fading-out read of teleporting lanes: integer part and fraction.
    old_base: V,
    old_frac: V,
    /// `1 / frames` on teleporting lanes, 0 elsewhere: the old read's weight is
    /// `(frames - j) fade`.
    fade: V,
    frames: V,
    fading: bool,
    lo: V,
    hi: V,
    /// Largest `|dD/dn|`.
    pub max_slew: V,
    /// Distance (samples) between the current delay and a target past which the lane
    /// crossfades instead of gliding.
    pub teleport: V,
}

#[thermite::no_panic_all]
impl<V: FloatVector> Propagation<V> {
    /// A line reaching back up to `max_samples`, every lane at the shortest delay (just
    /// over 1 sample, the cubic's limit), slope limited to `max_slew` samples per sample
    /// (e.g. 0.5), crossfading on jumps over `teleport` samples.
    #[inline(always)]
    pub fn new(max_samples: usize, max_slew: V::Element, teleport: V::Element) -> Self {
        let lo: V = thermite::const_splat!(ratio <V::Element>: 100001 / 100000);
        let (ring, max_samples) = LaneRing::for_delay(max_samples, 3, 4);
        let hi = V::splat(<V::Element as FloatElement>::from_int(
            max_samples as thermite::LargeInt,
        ))
        .max(lo);
        Self {
            ring,
            base: V::ONE,
            frac: lo - V::ONE,
            step: V::ZERO,
            j: V::ZERO,
            left: 0,
            old_base: V::ONE,
            old_frac: lo - V::ONE,
            fade: V::ZERO,
            frames: V::ZERO,
            fading: false,
            lo,
            hi,
            max_slew: V::splat(max_slew),
            teleport: V::splat(teleport),
        }
    }

    /// The delay (samples) of the main read now, or at a block's end, where its ramp landed.
    #[inline(always)]
    pub fn delay(&self) -> V {
        self.base + self.j.mul_adde(self.step, self.frac)
    }

    /// Whether some lane is crossfading a teleport in the current block.
    #[inline(always)]
    pub fn fading(&self) -> bool {
        self.fading
    }

    /// Folds the ramp so far into the integer and fractional parts and starts a new
    /// block position.
    #[inline(always)]
    fn settle(&mut self) {
        let u = self.j.mul_adde(self.step, self.frac);
        let fl = u.floor();
        self.base += fl;
        self.frac = u - fl;
        self.j = V::ZERO;
        self.step = V::ZERO;
        self.left = 0;
        self.fade = V::ZERO;
        self.fading = false;
    }

    /// `d` clamped to the line, split into integer part and fraction.
    #[inline(always)]
    fn split(&self, d: V) -> (V, V) {
        let d = d.max(self.lo).min(self.hi);
        let fl = d.floor();
        (fl, d - fl)
    }

    /// Moves every lane to delay `delay` (samples) now, without a ramp or crossfade.
    #[inline(always)]
    pub fn snap(&mut self, delay: V) {
        self.settle();
        (self.base, self.frac) = self.split(delay);
    }

    /// Moves lane `lane` to delay `delay` now (a new voice), stopping its ramp or
    /// crossfade. The other lanes continue theirs.
    ///
    /// # Panics
    ///
    /// If `lane` is out of range.
    #[inline(always)]
    #[may_panic]
    pub fn snap_lane(&mut self, lane: usize, delay: V::Element) {
        let (b, f) = self.split(V::splat(delay));
        // The lane's ramp position is `base + j step + frac`. With its step zeroed, the
        // fraction absorbs nothing more this block.
        self.base = self.base.insertv(lane, b.extractv(0));
        self.frac = self.frac.insertv(lane, f.extractv(0));
        self.step = self.step.insertv(lane, V::Element::ZERO);
        self.fade = self.fade.insertv(lane, V::Element::ZERO);
    }

    /// Sets each lane's delay (samples) to reach by the end of the next `frames` ticks.
    /// See the type docs for the slew limit and teleports. Call once per block, before
    /// its ticks. `frames = 0` snaps.
    #[inline(always)]
    pub fn set_target(&mut self, target: V, frames: usize) {
        self.retarget(target, frames, None, None);
    }

    /// [`set_target`](Self::set_target) with the motion decided by the caller (e.g. a
    /// [`Smoother`](super::motion::Smoother)'s [`MotionBlock`](super::motion::MotionBlock)):
    /// lanes in `teleport` crossfade and the others glide, whatever the distance (the
    /// `teleport` field is not used), and each lane's glide is spread over `ramp` frames
    /// (at least `frames`, so this block covers `frames / ramp` of the way). Call every
    /// block with the frames left, and the delay then moves in one straight line, a constant pitch.
    #[inline(always)]
    pub fn set_target_with(&mut self, target: V, frames: usize, ramp: V, teleport: V::Mask) {
        self.retarget(target, frames, Some(ramp), Some(teleport));
    }

    #[inline(always)]
    fn retarget(&mut self, target: V, frames: usize, ramp: Option<V>, teleport: Option<V::Mask>) {
        self.settle();
        if frames == 0 {
            (self.base, self.frac) = self.split(target);
            return;
        }
        let (tb, tf) = self.split(target);
        // Target minus current, from the split parts so long delays keep the fraction.
        let diff = (tb - self.base) + (tf - self.frac);
        let n = V::splat(<V::Element as FloatElement>::from_int(frames as thermite::LargeInt));
        let jump = match teleport {
            Some(m) => m,
            None => diff.abs().cmp_gt(self.teleport),
        };
        let part = match ramp {
            Some(r) => diff * (n / r.max(n)),
            None => diff,
        };
        let reach = self.max_slew * n;
        let glide = part.max(reach.neg()).min(reach);
        self.step = jump.select(V::ZERO, glide / n);
        self.fading = jump.any();
        if self.fading {
            self.old_base = self.base;
            self.old_frac = self.frac;
            self.base = jump.select(tb, self.base);
            self.frac = jump.select(tf, self.frac);
            self.fade = jump.select(V::ONE / n, V::ZERO);
        }
        self.frames = n;
        self.left = frames;
    }

    /// Zeroes lane `lane`'s history in `buf` (this node's buffer), for a new voice.
    ///
    /// # Panics
    ///
    /// If `lane` is out of range or `buf` is shorter than the node's buffer.
    #[inline(always)]
    #[may_panic]
    pub fn clear_lane(&self, buf: &mut [V::Element], lane: usize) {
        assert!(lane < V::LANES, "lane out of range");
        self.ring.clear_lane::<V>(buf, lane);
    }
}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits> Propagation<V>
where
    <V::Bits as GenericVector>::Element: NumCast,
    V::Bits: VectorIndices<V>,
{
    /// The cubic read at integer delay `base + fl` (as floats) and fraction `t`.
    ///
    /// # Safety
    ///
    /// `buf` holds at least the ring's `len` elements.
    #[inline(always)]
    unsafe fn read(&self, buf: &[V::Element], whole: V, t: V) -> V {
        unsafe { self.ring.cubic::<V>(buf, whole.cast::<V::Bits>(), t) }
    }
}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits> SliceNode<V> for Propagation<V>
where
    <V::Bits as GenericVector>::Element: NumCast,
    V::Bits: VectorIndices<V>,
{
    // A transposed read and a spline (twice while crossfading). The ring index and the
    // block counter are the only recurrences.
    const LATENCY: usize = 1;
    const FMA_OPS: usize = 14;

    #[inline(always)]
    fn buffer_len(&self) -> usize {
        self.ring.len::<V>()
    }

    #[inline(always)]
    #[may_panic]
    fn tick_p<P: Policy>(&mut self, buf: &mut [V::Element], x: V) -> V {
        // Asserts `buf` holds the ring, which the reads rely on.
        self.ring.push::<V>(buf, x);
        if self.left > 0 {
            self.left -= 1;
            self.j += V::ONE;
        }
        let u = self.j.mul_adde(self.step, self.frac);
        let fl = u.floor();
        // SAFETY (both reads): `push` checked the length.
        let mut y = unsafe { self.read(buf, self.base + fl, u - fl) };
        if self.fading {
            let old = unsafe { self.read(buf, self.old_base, self.old_frac) };
            let w = (self.frames - self.j) * self.fade;
            y = w.mul_adde(old - y, y);
            if self.left == 0 {
                self.fading = false;
                self.fade = V::ZERO;
            }
        }
        y
    }

    #[inline(always)]
    #[may_panic]
    fn reset(&mut self, buf: &mut [V::Element]) {
        buf[..self.ring.len::<V>()].fill(V::Element::ZERO);
        self.ring.reset();
    }
}
