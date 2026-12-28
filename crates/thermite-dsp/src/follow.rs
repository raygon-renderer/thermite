//! Parameter smoothers.
//!
//! Both followers are three one-pole stages in series, tuned by a halfway response
//! time: how long the output takes to get halfway to a new input value. The first
//! sample after a reset jumps straight to the input.

use thermite::const_splat;
use thermite::math::TranscendentalMath;
use thermite::math::policy::Policy;
use thermite::prelude::*;

use crate::math::flush_n;
use crate::node::Node;

/// Per-stage coefficient for a three-stage follower that reaches halfway in `samples`
/// samples. Measured in f64: within 0.2% from 10 to 100k samples, 0.77% at 500k.
#[inline(always)]
#[thermite::no_panic]
pub fn halfway_coeff<V: TranscendentalMath>(samples: V) -> V {
    let r0 = samples.max(V::ONE).ln() - const_splat!(ratio <V::Element>: 861624594696583 / 1000000000000000);
    let r1 = V::ONE / (V::ONE + (-r0).exp());
    let r2 = r1 * const_splat!(ratio <V::Element>: 113228543863477 / 100000000000000)
        - const_splat!(ratio <V::Element>: 1322853859 / 10000000000);
    V::ONE - r2.min(const_splat!(ratio <V::Element>: 9999999 / 10000000))
}

/// Symmetric smoother: three one-poles `v = c x + (1 - c) v`,
/// computed as `v += c (x - v)`.
///
/// In f32 a long response time stalls short of the input: once `c (x - v)` is under
/// half an ulp of `v` it rounds away, so each stage stops within `2^-25 / c` of its
/// input (for `v` in 0.5...1). Simulated at 100k samples (three stages, target 0.8):
/// this form ends 0.42% low and the direct `c x + (1 - c) v` 0.75%. At 10k, 0.04% and
/// 0.07%. f64 lanes, or `Compensated` f32 lanes, settle exactly.
#[derive(Debug, Clone, Copy)]
pub struct Follow<V> {
    v1: V,
    v2: V,
    v3: V,
    coeff: V,
    /// 1 for the first sample after a reset (unless [`set_value`](Follow::set_value) gave the
    /// value to start from), then `coeff`.
    coeff_now: V,
}

#[thermite::no_panic_all]
impl<V: TranscendentalMath> Follow<V> {
    /// A smoother reaching halfway in `response_time` seconds.
    #[inline(always)]
    pub fn new(sample_rate: V, response_time: V) -> Self {
        Self::from_samples(response_time * sample_rate)
    }

    /// A smoother reaching halfway in `samples` samples.
    #[inline(always)]
    pub fn from_samples(samples: V) -> Self {
        Self {
            v1: V::ZERO,
            v2: V::ZERO,
            v3: V::ZERO,
            coeff: halfway_coeff(samples),
            coeff_now: V::ONE,
        }
    }

    /// [`new`](Self::new) with one sample rate (Hz) and response time (seconds) for
    /// every lane.
    #[inline(always)]
    pub fn splat(sample_rate: V::Element, response_time: V::Element) -> Self {
        Self::new(V::splat(sample_rate), V::splat(response_time))
    }

    /// Changes the response time, keeping the state.
    #[inline(always)]
    pub fn set_response_time(&mut self, sample_rate: V, response_time: V) {
        self.coeff = halfway_coeff(response_time * sample_rate);
        // Lanes still waiting for their first sample keep jumping.
        self.coeff_now = self.coeff_now.cmp_lt(V::ONE).select(self.coeff, self.coeff_now);
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> Follow<V> {
    /// Current output.
    #[inline(always)]
    pub fn value(&self) -> V {
        self.v3
    }

    /// Jumps to `x` immediately and follows from there.
    #[inline(always)]
    pub fn set_value(&mut self, x: V) {
        (self.v1, self.v2, self.v3) = (x, x, x);
        self.coeff_now = self.coeff;
    }

    /// Clears the state. The next sample jumps to its input.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.set_value(V::ZERO);
        self.coeff_now = V::ONE;
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> Node<V> for Follow<V> {
    // Each stage's v -> v is a sub and an FMA.
    const LATENCY: usize = 7;
    const FMA_OPS: usize = 3;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        let c = self.coeff_now;
        self.v1 = c.mul_adde(x - self.v1, self.v1);
        self.v2 = c.mul_adde(self.v1 - self.v2, self.v2);
        self.v3 = c.mul_adde(self.v2 - self.v3, self.v3);
        [self.v1, self.v2, self.v3] = flush_n::<V, P, 3>([self.v1, self.v2, self.v3]);
        self.coeff_now = self.coeff;
        self.v3
    }

    #[inline(always)]
    fn reset(&mut self) {
        Follow::reset(self);
    }
}

/// Attack/release smoother: each stage moves toward its input
/// by the attack coefficient when rising and the release coefficient when falling.
#[derive(Debug, Clone, Copy)]
pub struct AFollow<V> {
    v1: V,
    v2: V,
    v3: V,
    acoeff: V,
    rcoeff: V,
    acoeff_now: V,
    rcoeff_now: V,
}

#[thermite::no_panic_all]
impl<V: TranscendentalMath> AFollow<V> {
    /// A smoother reaching halfway in `attack_time` seconds rising and `release_time`
    /// seconds falling.
    #[inline(always)]
    pub fn new(sample_rate: V, attack_time: V, release_time: V) -> Self {
        let acoeff = halfway_coeff(attack_time * sample_rate);
        let rcoeff = halfway_coeff(release_time * sample_rate);
        Self {
            v1: V::ZERO,
            v2: V::ZERO,
            v3: V::ZERO,
            acoeff,
            rcoeff,
            acoeff_now: V::ONE,
            rcoeff_now: V::ONE,
        }
    }

    /// [`new`](Self::new) with one sample rate (Hz), attack and release time (seconds)
    /// for every lane.
    #[inline(always)]
    pub fn splat(sample_rate: V::Element, attack_time: V::Element, release_time: V::Element) -> Self {
        Self::new(V::splat(sample_rate), V::splat(attack_time), V::splat(release_time))
    }

    /// Changes the attack and release times, keeping the state.
    #[inline(always)]
    pub fn set_time(&mut self, sample_rate: V, attack_time: V, release_time: V) {
        self.acoeff = halfway_coeff(attack_time * sample_rate);
        self.rcoeff = halfway_coeff(release_time * sample_rate);
        let started = self.acoeff_now.cmp_lt(V::ONE);
        self.acoeff_now = started.select(self.acoeff, self.acoeff_now);
        self.rcoeff_now = started.select(self.rcoeff, self.rcoeff_now);
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> AFollow<V> {
    /// Current output.
    #[inline(always)]
    pub fn value(&self) -> V {
        self.v3
    }

    /// Jumps to `x` immediately and follows from there.
    #[inline(always)]
    pub fn set_value(&mut self, x: V) {
        (self.v1, self.v2, self.v3) = (x, x, x);
        (self.acoeff_now, self.rcoeff_now) = (self.acoeff, self.rcoeff);
    }

    /// Clears the state. The next sample jumps to its input.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.set_value(V::ZERO);
        self.acoeff_now = V::ONE;
        self.rcoeff_now = V::ONE;
    }

    /// `v + max(0, x - v) a - max(0, v - x) r`, which is
    /// `v + (x - v) a` rising and `v + (x - v) r` falling.
    #[inline(always)]
    fn stage(x: V, v: V, a: V, r: V) -> V {
        let d = x - v;
        d.mul_adde(d.cmp_gt(V::ZERO).select(a, r), v)
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> Node<V> for AFollow<V> {
    // Each stage's v -> v is a sub, compare, blend and FMA.
    const LATENCY: usize = 11;
    const FMA_OPS: usize = 3;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        let (a, r) = (self.acoeff_now, self.rcoeff_now);
        self.v1 = Self::stage(x, self.v1, a, r);
        self.v2 = Self::stage(self.v1, self.v2, a, r);
        self.v3 = Self::stage(self.v2, self.v3, a, r);
        [self.v1, self.v2, self.v3] = flush_n::<V, P, 3>([self.v1, self.v2, self.v3]);
        self.acoeff_now = self.acoeff;
        self.rcoeff_now = self.rcoeff;
        self.v3
    }

    #[inline(always)]
    fn reset(&mut self) {
        AFollow::reset(self);
    }
}

/// Linear ramp to a target over a given number of samples, then held: block-rate
/// parameters (gains, mix amounts, pan positions) spread over the samples of a block so
/// they do not step.
///
/// [`set_target`](Self::set_target) at the start of each block. The ramp lands on the
/// target exactly on its last sample, so rounding never accumulates across blocks. As a
/// [`Node`] it outputs its value (ignoring the input), and [`gain`](Self::gain) multiplies by
/// it instead.
#[derive(Debug, Clone, Copy)]
pub struct LinearRamp<V> {
    value: V,
    target: V,
    step: V,
    left: usize,
}

#[thermite::no_panic_all]
impl<V: FloatVector> LinearRamp<V> {
    /// A ramp holding `value`.
    #[inline(always)]
    pub fn new(value: V) -> Self {
        Self {
            value,
            target: value,
            step: V::ZERO,
            left: 0,
        }
    }

    /// Moves to `target` over the next `frames` samples (`frames = 0` jumps).
    #[inline(always)]
    pub fn set_target(&mut self, target: V, frames: usize) {
        self.target = target;
        self.left = frames;
        if frames == 0 {
            self.value = target;
        } else {
            let n = V::splat(<V::Element as thermite::element::FloatElement>::from_int(
                frames as thermite::LargeInt,
            ));
            self.step = (target - self.value) / n;
        }
    }

    /// The current value (the next sample's output is one step further while ramping).
    #[inline(always)]
    pub fn value(&self) -> V {
        self.value
    }

    /// The value being ramped to.
    #[inline(always)]
    pub fn target(&self) -> V {
        self.target
    }

    /// Whether a ramp is in progress.
    #[inline(always)]
    pub fn is_ramping(&self) -> bool {
        self.left > 0
    }

    /// Advances one sample and returns the new value.
    #[inline(always)]
    pub fn advance(&mut self) -> V {
        if self.left > 0 {
            self.left -= 1;
            self.value = if self.left == 0 { self.target } else { self.value + self.step };
        }
        self.value
    }

    /// Advances one sample and returns `x` times the new value.
    #[inline(always)]
    pub fn gain(&mut self, x: V) -> V {
        x * self.advance()
    }

    /// Advances one sample and crossfades: `a (1 - v) + b v` at the new value `v`.
    #[inline(always)]
    pub fn crossfade(&mut self, a: V, b: V) -> V {
        self.advance().mix(a, b)
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> Node<V> for LinearRamp<V> {
    const LATENCY: usize = 3;
    const FMA_OPS: usize = 1;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, _: V) -> V {
        self.advance()
    }

    /// Finishes any ramp at its target.
    #[inline(always)]
    fn reset(&mut self) {
        (self.value, self.left) = (self.target, 0);
    }
}
