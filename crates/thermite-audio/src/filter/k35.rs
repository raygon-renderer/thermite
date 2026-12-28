//! Korg 35 (Sallen-Key) lowpass and highpass.

use thermite::math::policy::Policy;
use thermite::math::{TranscendentalMath, TranscendentalMathWithPolicy};
use thermite::prelude::*;

use thermite_dsp::math::flush_n;
use thermite_dsp::node::Node;

/// Topology-preserving one-pole state update: returns the lowpass output of `x` and
/// advances `z`.
#[inline(always)]
#[thermite::no_panic]
fn tpt_lp<V: FloatVector>(z: &mut V, x: V, big_g: V) -> V {
    let v = (x - *z) * big_g;
    let lp = v + *z;
    *z = lp + v;
    lp
}

/// Korg 35 filter, the Sallen-Key topology of the MS-10 / MS-20, as W. Pirkle's
/// topology-preserving model (application notes AN-5 and AN-7, 2013): two one-poles and
/// a one-pole in the positive feedback path, gain `K`, with the delay-free loop solved
/// exactly (instantaneous loop gain `$K G (1 - G)$`, `$G = g / (1 + g)$`, `$g =
/// \tan(\pi f_c / f_s)$`, so the input of the loop is scaled by `$\alpha_0 = 1 / (1 - K
/// G + K G^2)$`).
///
/// Linear responses, exact under the bilinear transform at the prewarped cutoff:
///
/// ```math
/// H_{lp}(s) = \frac{1}{s^2 + (2 - K) s + 1}, \qquad H_{hp}(s) = \frac{s^2}{s^2 + (2 - K) s + 1},
/// ```
///
/// so `Q = 1 / (2 - K)` and `K = 2` self-oscillates. With [`saturate`](Self::saturate) on,
/// the summing node goes through `$\tanh(\theta u) / \theta$`, which bounds the
/// resonance and lets it scream musically near `K = 2`.
#[derive(Debug, Clone, Copy)]
pub struct K35<V> {
    big_g: V,
    alpha0: V,
    beta_a: V,
    beta_b: V,
    /// Feedback gain `K` (0...2).
    pub k: V,
    /// Drive `theta` of the summing-node saturation.
    pub drive: V,
    /// Whether the summing node saturates.
    pub saturate: bool,
    highpass: bool,
    z: [V; 3],
}

#[thermite::no_panic_all]
impl<V: TranscendentalMath> K35<V> {
    /// The lowpass at `cutoff` Hz with feedback `k`.
    #[inline(always)]
    pub fn lowpass(sample_rate: V, cutoff: V, k: V) -> Self {
        Self::build(sample_rate, cutoff, k, false)
    }

    /// The highpass at `cutoff` Hz with feedback `k`.
    #[inline(always)]
    pub fn highpass(sample_rate: V, cutoff: V, k: V) -> Self {
        Self::build(sample_rate, cutoff, k, true)
    }

    #[inline(always)]
    fn build(sample_rate: V, cutoff: V, k: V, highpass: bool) -> Self {
        let mut f = Self {
            big_g: V::ZERO,
            alpha0: V::ZERO,
            beta_a: V::ZERO,
            beta_b: V::ZERO,
            k,
            drive: V::ONE,
            saturate: false,
            highpass,
            z: [V::ZERO; 3],
        };
        f.set_cutoff(sample_rate, cutoff);
        f
    }

    /// Retunes (and re-solves the loop for the current `k`), keeping the state.
    #[inline(always)]
    pub fn set_cutoff(&mut self, sample_rate: V, cutoff: V) {
        let g = (V::PI * cutoff / sample_rate).tan();
        self.big_g = g / (V::ONE + g);
        self.update_k();
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> K35<V> {
    /// Re-solves the loop after `k` changed.
    #[inline(always)]
    pub fn update_k(&mut self) {
        let (g, k) = (self.big_g, self.k);
        let one_minus = V::ONE - g;
        self.alpha0 = V::ONE / (k * g).nmul_adde(one_minus, V::ONE);
        if self.highpass {
            // States of the second highpass (through K and the feedback lowpass) and the
            // feedback lowpass.
            (self.beta_a, self.beta_b) = (-(k * g * one_minus), one_minus);
        } else {
            // States of the second lowpass (through K and the feedback highpass) and the
            // feedback highpass.
            (self.beta_a, self.beta_b) = (k * one_minus * one_minus, -one_minus);
        }
    }

    /// Clears the state.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.z = [V::ZERO; 3];
    }
}

#[thermite::no_panic_all]
impl<V: TranscendentalMathWithPolicy> Node<V> for K35<V> {
    const LATENCY: usize = 24;
    const FMA_OPS: usize = 16;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        let big_g = self.big_g;
        // z[0]: input one-pole, z[1]: second one-pole, z[2]: feedback one-pole.
        let out = if self.highpass {
            let lp1 = tpt_lp(&mut self.z[0], x, big_g);
            let y1 = x - lp1;
            let s = self.beta_a.mul_adde(self.z[1], self.beta_b * self.z[2]);
            let mut u = self.alpha0 * (y1 + s);
            if self.saturate {
                u = (u * self.drive).tanh_p::<P>() / self.drive;
            }
            let hp2 = u - tpt_lp(&mut self.z[1], u, big_g);
            tpt_lp(&mut self.z[2], self.k * hp2, big_g);
            hp2
        } else {
            let y1 = tpt_lp(&mut self.z[0], x, big_g);
            let s = self.beta_a.mul_adde(self.z[1], self.beta_b * self.z[2]);
            let mut u = self.alpha0 * (y1 + s);
            if self.saturate {
                u = (u * self.drive).tanh_p::<P>() / self.drive;
            }
            let lp2 = tpt_lp(&mut self.z[1], u, big_g);
            tpt_lp(&mut self.z[2], self.k * lp2, big_g);
            lp2
        };
        self.z = flush_n::<V, P, 3>(self.z);
        out
    }

    #[inline(always)]
    fn reset(&mut self) {
        K35::reset(self);
    }
}
