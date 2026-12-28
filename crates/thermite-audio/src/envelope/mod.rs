//! Envelopes, ADSR, and one-shot triggered shapes ([`CosineShot`], [`ExpDecay`]).
//!
//! Also: [`ExpAdsr`] (analog-style exponential segments), [`Lfo`] (waveforms with phase
//! skew, sample-and-hold and smooth random), [`StepSeq`] (step sequencer with
//! probability and swing) and [`Portamento`] (pitch glides).

use thermite::math::TranscendentalMathWithPolicy;
use thermite::math::policy::Policy;
use thermite::prelude::*;

use thermite_dsp::math::flush;
use thermite_dsp::node::Node;

mod envelope_in;
mod exp_adsr;
mod glide;
mod lfo;
mod step_seq;

pub use envelope_in::{ControlIn, EnvelopeIn};
pub use exp_adsr::ExpAdsr;
pub use glide::Portamento;
pub use lfo::{Lfo, LfoWave};
pub use step_seq::StepSeq;

/// A control function of time (seconds), evaluated per lane at segment boundaries by
/// [`Envelope`]. Closures `FnMut(V) -> V` implement it.
pub trait Control<V> {
    /// The control value at time `t` seconds.
    fn value(&mut self, t: V) -> V;
}

impl<V, F: FnMut(V) -> V> Control<V> for F {
    #[inline(always)]
    fn value(&mut self, t: V) -> V {
        self(t)
    }
}

/// Start time of segment `n` of `span` seconds each. Rounded once however long the run is,
/// where adding a small step to a growing time would drift and then stop. The count splits
/// at 2^20 so both halves are exact in every float type.
#[inline(always)]
#[thermite::no_panic]
fn segment_time<V: FloatVector>(n: u64, span: V) -> V {
    let hi = V::splat(<V::Element as FloatElement>::from_int((n >> 20) as thermite::LargeInt));
    let lo = V::splat(<V::Element as FloatElement>::from_int((n & 0xF_FFFF) as thermite::LargeInt));
    let block: V = thermite::const_splat!(int <V::Element>: 1_048_576);
    (hi * block).mul_adde(span, lo * span)
}

/// Control-rate envelope or LFO: samples a function of time every `interval` samples
/// and ramps linearly between the samples. 2 ms is a typical interval.
///
/// Every segment is exactly `interval` samples, so all lanes refresh together.
pub struct Envelope<V, C> {
    control: C,
    /// Segments started since time 0.
    segments: u64,
    /// Seconds per segment.
    span: V,
    interval: usize,
    inv_interval: V,
    countdown: usize,
    value: V,
    slope: V,
    next: V,
}

impl<V: FloatVector, C: Control<V>> Envelope<V, C> {
    /// `interval` samples per segment (at least 1).
    #[inline(always)]
    pub fn new(sample_rate: V, interval: usize, mut control: C) -> Self {
        let interval = interval.max(1);
        let value = control.value(V::ZERO);
        let samples = V::splat(<V::Element as FloatElement>::from_int(interval as thermite::LargeInt));
        Self {
            control,
            segments: 0,
            span: V::ONE / sample_rate * samples,
            interval,
            inv_interval: V::ONE / samples,
            countdown: 0,
            value,
            slope: V::ZERO,
            next: value,
        }
    }
}

impl<V: FloatVector, C: Control<V>> Node<V> for Envelope<V, C> {
    const LATENCY: usize = 3;
    const FMA_OPS: usize = 1;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, _: V) -> V {
        if self.countdown == 0 {
            // Start the segment exactly at the last sampled value.
            self.value = self.next;
            self.segments = self.segments.wrapping_add(1);
            self.next = self.control.value(segment_time(self.segments, self.span));
            self.slope = (self.next - self.value) * self.inv_interval;
            self.countdown = self.interval;
        }
        let out = self.value;
        self.value = self.value + self.slope;
        self.countdown -= 1;
        out
    }

    /// Back to time 0, resampling the control there (a control with its own state
    /// keeps it).
    #[inline(always)]
    fn reset(&mut self) {
        let value = self.control.value(V::ZERO);
        (self.segments, self.countdown) = (0, 0);
        (self.value, self.slope, self.next) = (value, V::ZERO, value);
    }
}

/// The attack-decay-sustain shape at `time` seconds since the attack: a linear
/// rise to 1 over `attack`, a linear fall to `sustain` over `decay`, then `sustain`.
#[inline(always)]
#[thermite::no_panic]
pub fn ads<V: FloatVector>(attack: V, decay: V, sustain: V, time: V) -> V {
    let d = time - attack;
    let rising = time / attack;
    let falling = (d / decay).mix(V::ONE, sustain);
    time.cmp_lt(attack)
        .select(rising, d.cmp_lt(decay).select(falling, sustain))
}

/// Gated ADSR envelope. The input is the gate: a rise above 0 starts the attack, a fall
/// to 0 or below starts the release, which scales the ADS shape down linearly to 0 over
/// `release` seconds.
///
/// Each lane counts time since its attack and since its release, and starts released,
/// so a gate already high on the first sample attacks.
pub struct Adsr<V> {
    /// Attack time in seconds, 0 to 1.
    pub attack: V,
    /// Decay time in seconds, 1 to `sustain`.
    pub decay: V,
    /// Sustain level.
    pub sustain: V,
    /// Release time in seconds, down to 0.
    pub release: V,
    age: V,
    release_age: V,
    /// 1 while released, 0 while held.
    released: V,
    /// 0 until the first attack.
    attacked: V,
    sample_duration: V,
}

#[thermite::no_panic_all]
impl<V: FloatVector> Adsr<V> {
    /// An envelope at sample rate `sample_rate` Hz with times in seconds, starting
    /// released (output 0) until the gate first rises.
    #[inline(always)]
    pub fn new(sample_rate: V, attack: V, decay: V, sustain: V, release: V) -> Self {
        Self {
            attack,
            decay,
            sustain,
            release,
            age: V::ZERO,
            release_age: V::ZERO,
            released: V::ONE,
            attacked: V::ZERO,
            sample_duration: V::ONE / sample_rate,
        }
    }

    /// [`new`](Self::new) with the same sample rate (Hz), attack, decay and release
    /// (seconds) and sustain level for every lane.
    #[inline(always)]
    pub fn splat(
        sample_rate: V::Element,
        attack: V::Element,
        decay: V::Element,
        sustain: V::Element,
        release: V::Element,
    ) -> Self {
        Self::new(
            V::splat(sample_rate),
            V::splat(attack),
            V::splat(decay),
            V::splat(sustain),
            V::splat(release),
        )
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> Node<V> for Adsr<V> {
    const LATENCY: usize = 8;
    const FMA_OPS: usize = 10;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, gate: V) -> V {
        let on = gate.cmp_gt(V::ZERO);
        let released = self.released.cmp_gt(V::HALF);
        let attack = released & on;
        let release = !released & !on;
        self.age = attack.select(V::ZERO, self.age);
        self.attacked = attack.select(V::ONE, self.attacked);
        self.release_age = release.select(V::ZERO, self.release_age);
        self.released = attack.select(V::ZERO, release.select(V::ONE, self.released));

        let shape = ads(self.attack, self.decay, self.sustain, self.age);
        let fade = self
            .released
            .cmp_gt(V::HALF)
            .select((V::ONE - self.release_age / self.release).clamp(V::ZERO, V::ONE), V::ONE);
        let out = self.attacked.cmp_gt(V::HALF).select(shape * fade, V::ZERO);
        self.age = self.age + self.sample_duration;
        self.release_age = self.release_age + self.sample_duration;
        out
    }

    #[inline(always)]
    fn reset(&mut self) {
        (self.age, self.release_age, self.released, self.attacked) = (V::ZERO, V::ZERO, V::ONE, V::ZERO);
    }
}

/// `(1 - cos(pi u)) / 2`: the raised-cosine rise from 0 to 1 over `u` in 0...1, and
/// back down over `u` in 1...2.
#[inline(always)]
#[thermite::no_panic]
fn raised_cosine<V: TranscendentalMathWithPolicy, P: Policy>(u: V) -> V {
    (V::ONE - u.cos_pi_p::<P>()) * V::HALF
}

/// Seconds to samples.
#[inline(always)]
#[thermite::no_panic]
fn samples<V: FloatVector>(sample_rate: V, seconds: V) -> V {
    sample_rate * seconds
}

/// One-shot raised-cosine envelope per lane: from a trigger, `(1 - cos(pi t / attack))
/// / 2` up to 1 over `attack` seconds, 1 for `hold` seconds, `(1 + cos(pi t' /
/// release)) / 2` down to 0 over `release` seconds (`t'` from the release start), then
/// 0. The Hann window's halves, so the segments join with zero slope.
///
/// An input above 0 triggers its lane on that sample (as does [`trigger`](Self::trigger)),
/// restarting it from 0 whatever it was doing: an event stream such as
/// [`Poisson`](thermite_dsp::event::Poisson) drives it directly. Lanes start finished (0).
#[derive(Debug, Clone, Copy)]
pub struct CosineShot<V> {
    attack: V,
    hold_end: V,
    end: V,
    inv_attack: V,
    inv_release: V,
    /// Samples since the trigger.
    n: V,
}

#[thermite::no_panic_all]
impl<V: FloatVector> CosineShot<V> {
    /// Segment lengths in seconds per lane (each may be 0).
    #[inline(always)]
    pub fn new(sample_rate: V, attack: V, hold: V, release: V) -> Self {
        let (a, h, r) = (
            samples(sample_rate, attack),
            samples(sample_rate, hold),
            samples(sample_rate, release),
        );
        let end = a + h + r;
        Self {
            attack: a,
            hold_end: a + h,
            end,
            inv_attack: V::ONE / a,
            inv_release: V::ONE / r,
            n: end,
        }
    }

    /// Restarts the lanes in `m` from the start of the attack.
    #[inline(always)]
    pub fn trigger(&mut self, m: V::Mask) {
        self.n = m.select(V::ZERO, self.n);
    }
}

#[thermite::no_panic_all]
impl<V: TranscendentalMathWithPolicy> Node<V> for CosineShot<V> {
    // Only the sample counter recurs.
    const LATENCY: usize = 3;
    const FMA_OPS: usize = 14;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        self.trigger(x.cmp_gt(V::ZERO));
        let n = self.n;
        // u: 0...1 attack, 1 hold, 1...2 release, 2 done.
        let release = (n - self.hold_end).mul_adde(self.inv_release, V::ONE);
        let u = n.cmp_lt(self.attack).select(
            n * self.inv_attack,
            n.cmp_lt(self.hold_end)
                .select(V::ONE, n.cmp_lt(self.end).select(release, V::TWO)),
        );
        self.n = n + V::ONE;
        raised_cosine::<V, P>(u)
    }

    /// Every lane finished (0), as constructed.
    #[inline(always)]
    fn reset(&mut self) {
        self.n = self.end;
    }
}

/// One-shot exponential decay per lane, by recursive multiplication: from a trigger, an
/// optional raised-cosine attack `(1 - cos(pi t / attack)) / 2` over `attack` seconds,
/// then `d^m` on the `m`-th sample after it, `d = 10^(-3 / (t60 fs))` (60 dB down per
/// `t60` seconds). The attack covers the samples `n < attack fs`, so the decay starts
/// at 1 on sample `ceil(attack fs)`.
///
/// One multiply per sample: the relative error after `m` samples grows as `m` ulps
/// (plus `m` times the error in `d`), which for `f32` lanes is 0.6% after `10^5`
/// samples. Use `f64` lanes for long, exact tails.
///
/// Triggered like [`CosineShot`]: an input above 0, or [`trigger`](Self::trigger).
/// Lanes start silent.
#[derive(Debug, Clone, Copy)]
pub struct ExpDecay<V> {
    attack: V,
    inv_attack: V,
    d: V,
    value: V,
    n: V,
}

#[thermite::no_panic_all]
impl<V: TranscendentalMathWithPolicy> ExpDecay<V> {
    /// An `attack` (seconds, may be 0) then a decay of 60 dB per `t60` seconds.
    #[inline(always)]
    pub fn new(sample_rate: V, attack: V, t60: V) -> Self {
        let three: V = thermite::const_splat!(int <V::Element>: 3);
        let a = samples(sample_rate, attack);
        Self {
            attack: a,
            inv_attack: V::ONE / a,
            d: (-(three * V::LN_10) / (t60 * sample_rate)).exp(),
            value: V::ZERO,
            n: a,
        }
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> ExpDecay<V> {
    /// Restarts the lanes in `m` from the start of the attack.
    #[inline(always)]
    pub fn trigger(&mut self, m: V::Mask) {
        self.n = m.select(V::ZERO, self.n);
        self.value = m.select(V::ONE, self.value);
    }

    /// The per-sample decay factor `d`.
    #[inline(always)]
    pub fn factor(&self) -> V {
        self.d
    }
}

#[thermite::no_panic_all]
impl<V: TranscendentalMathWithPolicy> Node<V> for ExpDecay<V> {
    // The multiply recurs.
    const LATENCY: usize = 4;
    const FMA_OPS: usize = 14;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        self.trigger(x.cmp_gt(V::ZERO));
        let post = self.n.cmp_ge(self.attack);
        let out = post.select(self.value, raised_cosine::<V, P>(self.n * self.inv_attack));
        self.value = flush::<V, P>(post.select(self.value * self.d, self.value));
        self.n += V::ONE;
        out
    }

    /// Every lane silent, as constructed.
    #[inline(always)]
    fn reset(&mut self) {
        (self.value, self.n) = (V::ZERO, self.attack);
    }
}
