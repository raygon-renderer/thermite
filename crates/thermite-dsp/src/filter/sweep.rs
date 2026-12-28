//! A state-variable filter swept at control rate.

use thermite::math::TranscendentalMath;
use thermite::math::policy::Policy;

use super::svf::{Svf, SvfCoefs};
use crate::node::Node;

/// Which [`SvfCoefs`] design a [`SvfSweep`] uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SvfMode {
    /// [`SvfCoefs::lowpass`].
    Lowpass,
    /// [`SvfCoefs::highpass`].
    Highpass,
    /// [`SvfCoefs::bandpass`].
    Bandpass,
    /// [`SvfCoefs::notch`].
    Notch,
    /// [`SvfCoefs::peak`].
    Peak,
    /// [`SvfCoefs::allpass`].
    Allpass,
}

/// An [`Svf`] whose cutoff (Hz, per lane) moves linearly to a target over a given
/// number of samples ([`sweep`](Self::sweep)), with coefficients recomputed every
/// `refresh` samples (a `tan` per refresh, not per sample): filter sweeps and noise
/// shaped by control-rate envelopes. The Simper SVF tolerates coefficient changes at
/// any sample, so no state correction is needed.
///
/// A new cutoff reaches the coefficients at the next refresh, so a jump
/// (`sweep(target, 0)`) can lag by up to `refresh - 1` samples.
#[derive(Debug, Clone, Copy)]
pub struct SvfSweep<V> {
    /// The filter, whose coefficients are overwritten at every refresh.
    pub svf: Svf<V>,
    /// The response type, read at every refresh.
    pub mode: SvfMode,
    /// Quality factor per lane, read at every refresh.
    pub q: V,
    rate: V,
    cutoff: V,
    /// The sweep in progress: `start + step * done` after `done` samples, then `target`.
    start: V,
    target: V,
    step: V,
    done: V,
    left: usize,
    refresh: usize,
    count: usize,
}

#[thermite::no_panic_all]
impl<V: TranscendentalMath> SvfSweep<V> {
    /// A filter at `cutoff` Hz, quality `q`, sample rate `rate`, refreshing its
    /// coefficients every `refresh` samples.
    ///
    /// # Panics
    ///
    /// If `refresh` is zero.
    #[inline(always)]
    #[may_panic]
    pub fn new(mode: SvfMode, rate: V, cutoff: V, q: V, refresh: usize) -> Self {
        assert!(refresh > 0, "refresh at least every sample");
        let coefs = Self::design(mode, rate, cutoff, q);
        Self {
            svf: Svf::new(coefs),
            mode,
            q,
            rate,
            cutoff,
            start: cutoff,
            target: cutoff,
            step: V::ZERO,
            done: V::ZERO,
            left: 0,
            refresh,
            count: 0,
        }
    }

    #[inline(always)]
    fn design(mode: SvfMode, rate: V, cutoff: V, q: V) -> SvfCoefs<V> {
        match mode {
            SvfMode::Lowpass => SvfCoefs::lowpass_v(rate, cutoff, q),
            SvfMode::Highpass => SvfCoefs::highpass_v(rate, cutoff, q),
            SvfMode::Bandpass => SvfCoefs::bandpass_v(rate, cutoff, q),
            SvfMode::Notch => SvfCoefs::notch_v(rate, cutoff, q),
            SvfMode::Peak => SvfCoefs::peak_v(rate, cutoff, q),
            SvfMode::Allpass => SvfCoefs::allpass_v(rate, cutoff, q),
        }
    }

    /// The current cutoff per lane.
    #[inline(always)]
    pub fn cutoff(&self) -> V {
        self.cutoff
    }

    /// Moves the cutoff to `target` over the next `frames` samples (linearly in Hz), landing on
    /// it exactly.
    #[inline(always)]
    pub fn sweep(&mut self, target: V, frames: usize) {
        if frames == 0 {
            self.cutoff = target;
            self.left = 0;
            return;
        }
        let n = V::splat(<V::Element as thermite::element::FloatElement>::from_int(
            frames as thermite::LargeInt,
        ));
        (self.start, self.target) = (self.cutoff, target);
        self.step = (target - self.cutoff) / n;
        self.done = V::ZERO;
        self.left = frames;
    }
}

#[thermite::no_panic_all]
impl<V: TranscendentalMath> Node<V> for SvfSweep<V> {
    const LATENCY: usize = 17;
    const FMA_OPS: usize = 8;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        if self.count == 0 {
            self.svf.coefs = Self::design(self.mode, self.rate, self.cutoff, self.q);
        }
        self.count = if self.count + 1 == self.refresh {
            0
        } else {
            self.count + 1
        };
        if self.left > 0 {
            // From the start each time: a step under half an ulp of the cutoff would vanish.
            self.done += V::ONE;
            self.left -= 1;
            self.cutoff = if self.left == 0 { self.target } else { self.step.mul_adde(self.done, self.start) };
        }
        self.svf.tick_p::<P>(x)
    }

    /// Clears the filter state and redesigns at the next tick, keeping the cutoff and
    /// any sweep in progress.
    #[inline(always)]
    fn reset(&mut self) {
        self.svf.reset();
        self.count = 0;
    }
}
