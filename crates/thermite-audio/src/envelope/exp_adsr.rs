//! Analog-style ADSR with exponential segments.

use thermite::math::TranscendentalMath;
use thermite::math::policy::Policy;
use thermite::prelude::*;

use thermite_dsp::math::flush;
use thermite_dsp::node::Node;

/// Gated ADSR whose segments are capacitor charge curves, as an analog envelope
/// generator's: each segment heads exponentially for a target past its end point and
/// stops on reaching the end point, after N. Redmon, "Envelope generators" (EarLevel
/// Engineering, 2013). A segment of `n` samples aiming `ratio` beyond its span uses
///
/// ```math
/// c = \exp\left(-\frac{\ln((1 + \rho) / \rho)}{n}\right), \qquad y \leftarrow b + c\,y,
/// ```
///
/// with base `$b = (1 + \rho)(1 - c)$` for the attack (toward `$1 + \rho$`), `$(S -
/// \rho)(1 - c)$` for the decay and `$-\rho (1 - c)$` for the release. Small ratios
/// (`1e-4`) give strongly curved, analog-like segments, large ones (`100`) nearly
/// straight lines. From 0 the attack reaches 1 in exactly `attack` seconds. Decay and
/// release take their times to cover their whole span.
///
/// The input is the gate, as [`Adsr`](super::Adsr): a rise above 0 attacks from the
/// current level (legato retrigger without a click), a fall to 0 or below releases from
/// the current level. Every lane runs its own stage.
#[derive(Debug, Clone, Copy)]
pub struct ExpAdsr<V> {
    attack_coef: V,
    attack_base: V,
    /// Level that ends the attack: 1, or a little less where the last steps would round
    /// away.
    attack_top: V,
    decay_coef: V,
    decay_base: V,
    release_coef: V,
    release_base: V,
    sustain: V,
    out: V,
    /// 0 idle, 1 attack, 2 decay / sustain, 3 release.
    stage: V,
    gate: V,
}

#[thermite::no_panic_all]
impl<V: TranscendentalMath> ExpAdsr<V> {
    /// An envelope with times in seconds, sustain level `sustain` and curvature ratios
    /// `attack_ratio` (attack) and `decay_ratio` (decay and release). Redmon's defaults
    /// are 0.3 and 0.0001.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub fn new(
        sample_rate: V,
        attack: V,
        decay: V,
        sustain: V,
        release: V,
        attack_ratio: V,
        decay_ratio: V,
    ) -> Self {
        let ac = Self::coef(attack * sample_rate, attack_ratio);
        let dc = Self::coef(decay * sample_rate, decay_ratio);
        let rc = Self::coef(release * sample_rate, decay_ratio);
        // Near 1 a step is (1 - ac) (1 + ratio - y), and the output stalls once that is
        // below about half an EPSILON. This stops at twice that.
        let stall = V::ONE + attack_ratio - <V as FloatVector>::EPSILON / (V::ONE - ac);
        Self {
            attack_top: stall.max(V::HALF).min(V::ONE),
            attack_coef: ac,
            attack_base: (V::ONE + attack_ratio) * (V::ONE - ac),
            decay_coef: dc,
            decay_base: (sustain - decay_ratio) * (V::ONE - dc),
            release_coef: rc,
            release_base: -decay_ratio * (V::ONE - rc),
            sustain,
            out: V::ZERO,
            stage: V::ZERO,
            gate: V::ZERO,
        }
    }

    /// The per-sample coefficient of an `n`-sample segment aiming `ratio` past its end.
    #[inline(always)]
    fn coef(n: V, ratio: V) -> V {
        (-(((V::ONE + ratio) / ratio).ln() / n)).exp()
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> ExpAdsr<V> {
    /// The current level per lane.
    #[inline(always)]
    pub fn value(&self) -> V {
        self.out
    }

    /// Lanes whose envelope has finished its release (or never started).
    #[inline(always)]
    pub fn idle(&self) -> V::Mask {
        self.stage.cmp_eq(V::ZERO)
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> Node<V> for ExpAdsr<V> {
    const LATENCY: usize = 12;
    const FMA_OPS: usize = 10;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, gate: V) -> V {
        let three: V = thermite::const_splat!(int <V::Element>: 3);
        let on = gate.cmp_gt(V::ZERO);
        let was_on = self.gate.cmp_gt(V::ZERO);
        let rise = on & !was_on;
        let fall = !on & was_on;
        self.gate = gate;
        let mut stage = rise.select(V::ONE, self.stage);
        stage = fall.select(three, stage);

        let attack = stage.cmp_eq(V::ONE);
        let decay = stage.cmp_eq(V::TWO);
        let release = stage.cmp_eq(three);
        let a = self.attack_coef.mul_adde(self.out, self.attack_base);
        let d = self.decay_coef.mul_adde(self.out, self.decay_base);
        let r = self.release_coef.mul_adde(self.out, self.release_base);
        let mut out = attack.select(a, decay.select(d, release.select(r, self.out)));

        // End points: attack tops out at 1, decay settles on the sustain, release on 0.
        let top = attack & out.cmp_ge(self.attack_top);
        out = top.select(V::ONE, out);
        stage = top.select(V::TWO, stage);
        out = (decay & out.cmp_le(self.sustain)).select(self.sustain, out);
        let done = release & out.cmp_le(V::ZERO);
        out = done.select(V::ZERO, out);
        stage = done.select(V::ZERO, stage);

        self.stage = stage;
        self.out = flush::<V, P>(out);
        self.out
    }

    #[inline(always)]
    fn reset(&mut self) {
        (self.out, self.stage, self.gate) = (V::ZERO, V::ZERO, V::ZERO);
    }
}
