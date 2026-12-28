//! Diode ladder lowpass, solved without a unit delay in its feedback.

use thermite::math::policy::Policy;
use thermite::math::{TranscendentalMath, TranscendentalMathWithPolicy};
use thermite::prelude::*;

use thermite_dsp::math::flush_n;
use thermite_dsp::node::Node;

/// Diode ladder lowpass (the TB-303 / EMS VCS3 family). The stages of a diode ladder load
/// each other, so unlike the Moog ladder each one sees its neighbours: with `c` the
/// cutoff in rad/s and `k` the resonance (V. Zavalishin, "The Art of VA Filter Design",
/// rev. 2.1.2, sec. 5.10),
///
/// ```math
/// \begin{aligned}
/// \dot y_1 &= c\,(x - k y_4 + y_2 - y_1), &
/// \dot y_2 &= c\,(\tfrac{1}{2}(y_1 + y_3) - y_2), \\
/// \dot y_3 &= c\,(\tfrac{1}{2}(y_2 + y_4) - y_3), &
/// \dot y_4 &= c\,(\tfrac{1}{2} y_3 - y_4),
/// \end{aligned}
/// ```
///
/// whose response is `$H(s) = 1 / (8 (1 + s)^4 - 8 (1 + s)^2 + 1 + k)$` (`s` in units of
/// `c`): DC gain `1 / (1 + k)`, resonant peak near `$c / \sqrt 2$`, self-oscillation at
/// `k = 17`.
///
/// Each sample integrates it with the trapezoidal rule at the prewarped `$g = \tan(\pi
/// f_c / f_s)$` and solves the resulting tridiagonal system (plus the feedback corner)
/// exactly, so there is no unit delay in the loop and the response is the bilinear
/// transform of `H` with the cutoff exact. With [`saturate`](Self::saturate) on, the
/// first stage's input `x - k y_4` is then passed through `$\tanh(\theta u) / \theta$`
/// (`theta` = [`drive`](Self::drive)) and the ladder re-solved from it, one linearized
/// step of the nonlinear loop.
#[derive(Debug, Clone, Copy)]
pub struct DiodeLadder<V> {
    g: V,
    /// Resonance `k` (0...17).
    pub k: V,
    /// Drive `theta` of the input saturation.
    pub drive: V,
    /// Whether the first stage's input saturates.
    pub saturate: bool,
    c2: V,
    c3: V,
    c4: V,
    inv4: V,
    inv2: V,
    inv3: V,
    s: [V; 4],
}

#[thermite::no_panic_all]
impl<V: TranscendentalMath> DiodeLadder<V> {
    /// A linear ladder at `cutoff` Hz with resonance `k`.
    #[inline(always)]
    pub fn new(sample_rate: V, cutoff: V, k: V) -> Self {
        let mut f = Self {
            g: V::ZERO,
            k,
            drive: V::ONE,
            saturate: false,
            c2: V::ZERO,
            c3: V::ZERO,
            c4: V::ZERO,
            inv4: V::ZERO,
            inv2: V::ZERO,
            inv3: V::ZERO,
            s: [V::ZERO; 4],
        };
        f.set_cutoff(sample_rate, cutoff);
        f
    }

    /// Retunes, keeping the state.
    #[inline(always)]
    pub fn set_cutoff(&mut self, sample_rate: V, cutoff: V) {
        let g = (V::PI * cutoff / sample_rate).tan();
        let h = g * V::HALF;
        let one_g = V::ONE + g;
        // Back-substitution pivots of (I - g A), bottom row first.
        let inv4 = V::ONE / one_g;
        let c4 = h * inv4;
        let inv3 = V::ONE / h.nmul_adde(c4, one_g);
        let c3 = h * inv3;
        let inv2 = V::ONE / h.nmul_adde(c3, one_g);
        let c2 = h * inv2;
        (self.g, self.c2, self.c3, self.c4) = (g, c2, c3, c4);
        (self.inv4, self.inv2, self.inv3) = (inv4, inv2, inv3);
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> DiodeLadder<V> {
    /// Solves `(I - g A) y = s + g b u` with feedback `k` (`k = 0` when `u` is already
    /// the first stage's whole input).
    #[inline(always)]
    fn solve(&self, u: V, k: V) -> [V; 4] {
        let (g, h) = (self.g, self.g * V::HALF);
        let inv4 = self.inv4;
        let r1 = g.mul_adde(u, self.s[0]);
        // y4 = r4 / (1 + g) + c4 y3, y3 = e3 + c3 y2, y2 = e2 + c2 y1.
        let r4 = self.s[3] * inv4;
        let e3 = h.mul_adde(r4, self.s[2]) * self.inv3;
        let e2 = h.mul_adde(e3, self.s[1]) * self.inv2;
        // y4 = p + q y1.
        let p = self.c4.mul_adde(self.c3.mul_adde(e2, e3), r4);
        let q = self.c4 * self.c3 * self.c2;
        let gk = g * k;
        let num = gk.nmul_adde(p, g.mul_adde(e2, r1));
        let den = gk.mul_adde(q, g.nmul_adde(self.c2, V::ONE + g));
        let y1 = num / den;
        let y2 = self.c2.mul_adde(y1, e2);
        let y3 = self.c3.mul_adde(y2, e3);
        let y4 = self.c4.mul_adde(y3, r4);
        [y1, y2, y3, y4]
    }

    /// Clears the state.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.s = [V::ZERO; 4];
    }
}

#[thermite::no_panic_all]
impl<V: TranscendentalMathWithPolicy> Node<V> for DiodeLadder<V> {
    const LATENCY: usize = 40;
    const FMA_OPS: usize = 30;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        let mut y = self.solve(x, self.k);
        if self.saturate {
            let u = self.k.nmul_adde(y[3], x);
            let us = (u * self.drive).tanh_p::<P>() / self.drive;
            y = self.solve(us, V::ZERO);
        }
        let s = [
            y[0] + y[0] - self.s[0],
            y[1] + y[1] - self.s[1],
            y[2] + y[2] - self.s[2],
            y[3] + y[3] - self.s[3],
        ];
        self.s = flush_n::<V, P, 4>(s);
        y[3]
    }

    #[inline(always)]
    fn reset(&mut self) {
        DiodeLadder::reset(self);
    }
}
