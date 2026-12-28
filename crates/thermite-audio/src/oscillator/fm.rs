//! Phase-modulation operator with self-feedback, the building block of FM synthesis.

use thermite::math::TranscendentalMathWithPolicy;
use thermite::math::policy::Policy;
use thermite::prelude::*;

use super::Phase;
use thermite_dsp::node::Node;

/// Sine operator with a phase-modulation input and self-feedback:
///
/// ```math
/// y_n = \sin\left(2 \pi \left(\phi_n + m_n + \beta \frac{y_{n-1} + y_{n-2}}{2}\right)\right),
/// ```
///
/// `phi` the operator's own phase (cycles), `m` the modulation input (cycles, usually
/// another operator's output times an index) and `beta` the feedback amount (cycles per
/// unit output). Feeding back the mean of the last two outputs instead of the last one
/// damps the period-two oscillation that one-sample feedback falls into at high `beta`.
///
/// Chaining operators across nodes (`a.tick_pm(f_a, 0)` scaled into `b.tick_pm(f_b,
/// ..)`) gives the classic FM algorithms, all lanes independent. As a [`Node`] the input
/// is the frequency in Hz and the modulation is 0.
#[derive(Debug, Clone, Copy)]
pub struct FmOperator<V> {
    phase: Phase<V>,
    /// Feedback amount `beta` per lane, in cycles per unit output.
    pub feedback: V,
    y1: V,
    y2: V,
}

#[thermite::no_panic_all]
impl<V: FloatVector> FmOperator<V> {
    /// An operator at initial `phase` (cycles) with feedback `feedback`.
    #[inline(always)]
    pub fn new(sample_rate: V, phase: V, feedback: V) -> Self {
        Self {
            phase: Phase::new(sample_rate, phase),
            feedback,
            y1: V::ZERO,
            y2: V::ZERO,
        }
    }
}

#[thermite::no_panic_all]
impl<V: TranscendentalMathWithPolicy> FmOperator<V> {
    /// One sample at `hz` Hz with phase modulation `pm` (cycles).
    #[inline(always)]
    pub fn tick_pm_p<P: Policy>(&mut self, hz: V, pm: V) -> V {
        let (phase, _) = self.phase.advance(hz);
        let fb = (self.y1 + self.y2) * V::HALF;
        let p = self.feedback.mul_adde(fb, phase + pm);
        let y = (p + p).sin_pi_p::<P>();
        self.y2 = self.y1;
        self.y1 = y;
        y
    }

    /// [`tick_pm_p`](Self::tick_pm_p) under the default policy.
    #[inline(always)]
    pub fn tick_pm(&mut self, hz: V, pm: V) -> V {
        self.tick_pm_p::<crate::policy::DefaultAudioPolicy>(hz, pm)
    }
}

#[thermite::no_panic_all]
impl<V: TranscendentalMathWithPolicy> Node<V> for FmOperator<V> {
    // Feedback: y -> sin argument -> y.
    const LATENCY: usize = 30;
    const FMA_OPS: usize = 14;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, hz: V) -> V {
        self.tick_pm_p::<P>(hz, V::ZERO)
    }

    #[inline(always)]
    fn reset(&mut self) {
        self.phase.reset();
        (self.y1, self.y2) = (V::ZERO, V::ZERO);
    }
}
