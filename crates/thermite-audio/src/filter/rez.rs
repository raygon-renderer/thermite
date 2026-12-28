//! Paul Kellett's resonant two-pole filter.

use thermite::math::policy::Policy;
use thermite::math::{TranscendentalMath, TranscendentalMathWithPolicy};
use thermite::prelude::*;

use thermite_dsp::math::flush;
use thermite_dsp::node::Node;

/// Paul Kellett's resonant two-pole filter: lowpass (`lowrez`) or
/// bandpass (`bandrez`), with `tanh` taming the resonance so it saturates instead of
/// blowing up.
#[derive(Debug, Clone, Copy)]
pub struct Rez<V> {
    f: V,
    fb: V,
    /// 0 for lowpass, 1 for bandpass, per lane.
    pub bandpass: V,
    buf0: V,
    buf1: V,
}

#[thermite::no_panic_all]
impl<V: TranscendentalMath> Rez<V> {
    /// Resonant lowpass.
    #[inline(always)]
    pub fn lowrez(sample_rate: V, cutoff: V, q: V) -> Self {
        Self::with_mix(sample_rate, cutoff, q, V::ZERO)
    }

    /// Resonant bandpass.
    #[inline(always)]
    pub fn bandrez(sample_rate: V, center: V, q: V) -> Self {
        Self::with_mix(sample_rate, center, q, V::ONE)
    }

    #[inline(always)]
    fn with_mix(sample_rate: V, cutoff: V, q: V, bandpass: V) -> Self {
        let mut rez = Self {
            f: V::ZERO,
            fb: V::ZERO,
            bandpass,
            buf0: V::ZERO,
            buf1: V::ZERO,
        };
        rez.set_cutoff_q(sample_rate, cutoff, q);
        rez
    }

    /// `f = 2 sin(pi cutoff / sample_rate)`, `fb = q + q / (1 - f)`.
    ///
    /// The feedback has a pole at `f = 1` (a cutoff of a sixth of the sample rate), so `f`
    /// within 1/32 of 1 moves to that distance, a shift of about 3% in cutoff there.
    /// Above the pole the resonance feedback is negative.
    #[inline(always)]
    pub fn set_cutoff_q(&mut self, sample_rate: V, cutoff: V, q: V) {
        let nearest: V = thermite::const_splat!(ratio <V::Element>: 1 / 32);
        let f = (V::PI * cutoff / sample_rate).sin() * V::TWO;
        let gap = V::ONE - f;
        let near = gap.abs().cmp_lt(nearest);
        let gap = near.select(nearest.copysign(gap), gap);
        self.f = near.select(V::ONE - gap, f);
        self.fb = q + q / gap;
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> Rez<V> {
    /// Clears the state, keeping the coefficients.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.buf0 = V::ZERO;
        self.buf1 = V::ZERO;
    }
}

#[thermite::no_panic_all]
impl<V: TranscendentalMathWithPolicy> Node<V> for Rez<V> {
    // buf0 -> bp -> tanh -> FMA -> add -> FMA.
    const LATENCY: usize = 35;
    const FMA_OPS: usize = 14;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        let hp = x - self.buf0;
        let bp = self.buf0 - self.buf1;
        self.buf0 = flush::<V, P>(self.f.mul_adde(self.fb.mul_adde(bp.tanh_p::<P>(), hp), self.buf0));
        self.buf1 = flush::<V, P>(self.f.mul_adde(self.buf0 - self.buf1, self.buf1));
        self.bandpass.nmul_adde(self.buf0, self.buf1)
    }

    #[inline(always)]
    fn reset(&mut self) {
        Rez::reset(self);
    }
}
