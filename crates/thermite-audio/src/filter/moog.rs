//! Moog ladder lowpass.

use thermite::math::policy::Policy;
use thermite::math::{TranscendentalMath, TranscendentalMathWithPolicy};
use thermite::prelude::*;

use thermite_dsp::math::flush_n;
use thermite_dsp::node::Node;

/// Moog ladder lowpass: four one-pole stages with resonant
/// feedback, the last stage saturated by `tanh`.
#[derive(Debug, Clone, Copy)]
pub struct Moog<V> {
    p: V,
    k: V,
    rez: V,
    s: [V; 4],
    px: V,
    ps: [V; 3],
}

#[thermite::no_panic_all]
impl<V: TranscendentalMath> Moog<V> {
    /// A ladder at `cutoff` Hz with resonance `q` (0...1).
    #[inline(always)]
    pub fn new(sample_rate: V, cutoff: V, q: V) -> Self {
        let mut moog = Self {
            p: V::ZERO,
            k: V::ZERO,
            rez: V::ZERO,
            s: [V::ZERO; 4],
            px: V::ZERO,
            ps: [V::ZERO; 3],
        };
        moog.set_cutoff_q(sample_rate, cutoff, q);
        moog
    }

    /// Coefficients: `c = 2 cutoff / sample_rate`, `p = c (1.8 - 0.8 c)`,
    /// `k = 2 sin(c pi / 2) - 1`, `t1 = 1.386249 (1 - p)`, `t2 = 12 + t1^2`,
    /// `rez = q (t2 + 6 t1) / (t2 - 6 t1)`.
    #[inline(always)]
    pub fn set_cutoff_q(&mut self, sample_rate: V, cutoff: V, q: V) {
        use thermite::const_splat;
        let c = cutoff * V::TWO / sample_rate;
        let p = c * c.nmul_adde(
            const_splat!(ratio <V::Element>: 8 / 10),
            const_splat!(ratio <V::Element>: 18 / 10),
        );
        let k = (c * V::FRAC_PI_2).sin() * V::TWO - V::ONE;
        let t1 = (V::ONE - p) * const_splat!(ratio <V::Element>: 1386249 / 1000000);
        let t2 = t1.mul_adde(t1, const_splat!(int <V::Element>: 12));
        let six_t1 = t1 * const_splat!(int <V::Element>: 6);
        (self.p, self.k, self.rez) = (p, k, q * (t2 + six_t1) / (t2 - six_t1));
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> Moog<V> {
    /// Clears the state, keeping the coefficients.
    #[inline(always)]
    pub fn reset(&mut self) {
        (self.s, self.px, self.ps) = ([V::ZERO; 4], V::ZERO, [V::ZERO; 3]);
    }
}

#[thermite::no_panic_all]
impl<V: TranscendentalMathWithPolicy> Node<V> for Moog<V> {
    // s3 -> x -> s0 -> s1 -> s2 -> s3, the last through tanh.
    const LATENCY: usize = 65;
    const FMA_OPS: usize = 22;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, input: V) -> V {
        let (p, k) = (self.p, self.k);
        let x = self.rez.nmul_adde(self.s[3], input);
        self.s[0] = k.nmul_adde(self.s[0], (x + self.px) * p);
        self.s[1] = k.nmul_adde(self.s[1], (self.s[0] + self.ps[0]) * p);
        self.s[2] = k.nmul_adde(self.s[2], (self.s[1] + self.ps[1]) * p);
        self.s[3] = k.nmul_adde(self.s[3], (self.s[2] + self.ps[2]) * p).tanh_p::<P>();
        self.s = flush_n::<V, P, 4>(self.s);
        self.px = x;
        self.ps = [self.s[0], self.s[1], self.s[2]];
        self.s[3]
    }

    #[inline(always)]
    fn reset(&mut self) {
        Moog::reset(self);
    }
}
