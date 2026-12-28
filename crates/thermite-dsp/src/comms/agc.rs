//! Automatic gain control with a log-domain update.

use thermite::math::TranscendentalMathWithPolicy;
use thermite::math::policy::Policy;
use thermite::prelude::*;

use crate::node::Node;
use crate::policy::DefaultDspPolicy;

/// Automatic gain control: `$y_n = g_n x_n$` with the gain adapted in the log domain
/// toward an output power `$R^2$`,
///
/// ```math
/// P_n = P_{n-1} + a\,(|y_n|^2 - P_{n-1}), \qquad
/// \ln g_{n+1} = \ln g_n - \frac{\mu}{2}\left(\ln P_n - \ln R^2\right),
/// ```
///
/// In the log domain the loop is
/// linear and its speed does not depend on the signal level: with `a = 1` and a
/// constant-envelope input `$|x| = A$` the gain error decays exactly as
/// `$\ln g_n - \ln(R/A) = (1-\mu)^n (\ln g_0 - \ln(R/A))$`. Smaller `a` averages the
/// power first (needed for real signals, whose `$x^2$` swings every half cycle). The power
/// is floored at the smallest normal number and the gain clamped to `max_gain`, so
/// silence cannot drive it to infinity. The measured power is capped at
/// `$R^2 \max(g_{max}, 32)^4$` (finite), so an overflowing input decays out of the average within a few samples.
#[derive(Debug, Clone, Copy)]
pub struct Agc<V> {
    log_gain: V,
    power: V,
    ln_target: V,
    half_mu: V,
    avg: V,
    one_minus_avg: V,
    max_power: V,
    max_log_gain: V,
    log_gain0: V,
}

#[thermite::no_panic_all]
impl<V: TranscendentalMathWithPolicy> Agc<V> {
    /// A gain control toward output rms `target`, with loop gain `mu` (in `(0, 1]`, the
    /// fraction of the log-gain error removed per sample), power averaging `avg` (in
    /// `(0, 1]`, 1 = none), initial gain `gain` and largest gain `max_gain`.
    #[inline(always)]
    pub fn new(target: V, mu: V, avg: V, gain: V, max_gain: V) -> Self {
        let log_gain = gain.ln();
        // The cap must stay well above the target power however small `max_gain` is, or the
        // loop never sees that the output is too loud.
        let g = max_gain.max(V::splat(V::Element::from_int(32)));
        Self {
            log_gain,
            power: (target * target),
            ln_target: (target * target).ln(),
            half_mu: mu * V::HALF,
            avg,
            one_minus_avg: V::ONE - avg,
            max_power: (target * target * g * g * g * g).min(V::MAX),
            max_log_gain: max_gain.ln(),
            log_gain0: log_gain,
        }
    }

    /// The current gain.
    #[inline(always)]
    pub fn gain(&self) -> V {
        self.log_gain.exp()
    }

    /// The current natural log of the gain.
    #[inline(always)]
    pub fn log_gain(&self) -> V {
        self.log_gain
    }

    /// Updates from the output power `p`.
    #[inline(always)]
    fn update<P: Policy>(&mut self, p: V) {
        // Ceiling so an overflowed |y|^2 decays back quickly. The two-product mix is exact
        // at avg = 0, 1.
        let p = p.min(self.max_power);
        self.power = p.mul_adde(self.avg, self.power * self.one_minus_avg);
        let lp = self.power.max(V::MIN_POSITIVE).ln_p::<P>();
        let lg = self.half_mu.nmul_adde(lp - self.ln_target, self.log_gain);
        self.log_gain = lg.min(self.max_log_gain);
    }

    /// One complex sample: returns `$g\,(re + j\,im)$` and updates the gain from its power.
    #[inline(always)]
    pub fn tick_iq_p<P: Policy>(&mut self, re: V, im: V) -> (V, V) {
        let g = self.log_gain.exp_p::<P>();
        let (yr, yi) = (re * g, im * g);
        self.update::<P>(yr.mul_adde(yr, yi * yi));
        (yr, yi)
    }

    /// [`tick_iq_p`](Self::tick_iq_p) under [`DefaultDspPolicy`].
    #[inline(always)]
    pub fn tick_iq(&mut self, re: V, im: V) -> (V, V) {
        self.tick_iq_p::<DefaultDspPolicy>(re, im)
    }
}

#[thermite::no_panic_all]
impl<V: TranscendentalMathWithPolicy> Node<V> for Agc<V> {
    // exp -> mul -> power update -> ln -> fma: the whole chain is loop-carried.
    const LATENCY: usize = 60;
    const FMA_OPS: usize = 30;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        let g = self.log_gain.exp_p::<P>();
        let y = x * g;
        self.update::<P>(y * y);
        y
    }

    /// Back to the initial gain, with the power estimate at the target.
    #[inline(always)]
    fn reset(&mut self) {
        self.log_gain = self.log_gain0;
        self.power = self.ln_target.exp();
    }
}
