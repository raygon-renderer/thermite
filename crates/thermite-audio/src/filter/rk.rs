//! Moog ladder integrated with classic Runge-Kutta.

use thermite::const_splat;
use thermite::math::TranscendentalMath;
use thermite::math::policy::Policy;
use thermite::prelude::*;

use thermite_dsp::math::{count, flush_n};
use thermite_dsp::node::Node;

/// Soft saturator `$S(v) = 3 (w - w^3 / 3)$`, `$w = \text{clamp}(v / 3, -1, 1)$`: unit slope
/// at 0, flat at `+-2` beyond `|v| = 3`.
#[inline(always)]
#[thermite::no_panic]
fn sat<V: FloatVector>(v: V) -> V {
    let third: V = const_splat!(ratio <V::Element>: 1 / 3);
    let w = (v * third).max(-V::ONE).min(V::ONE);
    let three: V = const_splat!(int <V::Element>: 3);
    (w * w * third).nmul_adde(w, w) * three
}

/// Moog ladder as its ordinary differential equation, integrated by fourth-order
/// Runge-Kutta in `M` substeps per sample (input held across them):
///
/// ```math
/// \dot y_1 = \omega_c [S(x - r y_4) - S(y_1)], \qquad \dot y_i = \omega_c [S(y_{i-1}) -
/// S(y_i)],\ i = 2, 3, 4,
/// ```
///
/// `S` a cubic soft saturator. The explicit integrator needs `$\omega_c h$` small (`h =
/// 1 / (M f_s)`); `M = 4` keeps the cutoff accurate to a few kHz at 48 kHz. Linear
/// response `$1 / (r + (1 + s / \omega_c)^4)$` at small levels, DC gain `1 / (1 + r)`
/// exactly at any level, self-oscillation from `r = 4`, held to a finite amplitude by `S`.
#[derive(Debug, Clone, Copy)]
pub struct RkLadder<V, const M: usize = 4> {
    wh: V,
    /// Feedback `r` (0...4.5).
    pub r: V,
    y: [V; 4],
}

#[thermite::no_panic_all]
impl<V: TranscendentalMath, const M: usize> RkLadder<V, M> {
    /// A ladder at `cutoff` Hz with feedback `r`.
    #[inline(always)]
    pub fn new(sample_rate: V, cutoff: V, r: V) -> Self {
        let mut f = Self {
            wh: V::ZERO,
            r,
            y: [V::ZERO; 4],
        };
        f.set_cutoff(sample_rate, cutoff);
        f
    }

    /// Retunes, keeping the state.
    #[inline(always)]
    pub fn set_cutoff(&mut self, sample_rate: V, cutoff: V) {
        self.wh = V::TAU * cutoff / (sample_rate * count::<V>(M));
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector, const M: usize> RkLadder<V, M> {
    /// `h dy/dt` at `y` for input `x`.
    #[inline(always)]
    fn deriv(&self, x: V, y: [V; 4]) -> [V; 4] {
        let s = [sat(y[0]), sat(y[1]), sat(y[2]), sat(y[3])];
        let w = self.wh;
        [
            w * (sat(self.r.nmul_adde(y[3], x)) - s[0]),
            w * (s[0] - s[1]),
            w * (s[1] - s[2]),
            w * (s[2] - s[3]),
        ]
    }

    /// Clears the state.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.y = [V::ZERO; 4];
    }
}

/// `a + b c` per element.
#[inline(always)]
#[thermite::no_panic]
fn axpy<V: FloatVector>(a: [V; 4], b: [V; 4], c: V) -> [V; 4] {
    [
        b[0].mul_adde(c, a[0]),
        b[1].mul_adde(c, a[1]),
        b[2].mul_adde(c, a[2]),
        b[3].mul_adde(c, a[3]),
    ]
}

#[thermite::no_panic_all]
impl<V: FloatVector, const M: usize> Node<V> for RkLadder<V, M> {
    const LATENCY: usize = 160 * M;
    const FMA_OPS: usize = 120 * M;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        let sixth: V = const_splat!(ratio <V::Element>: 1 / 6);
        let mut m = 0;
        while m < M {
            let y = self.y;
            let k1 = self.deriv(x, y);
            let k2 = self.deriv(x, axpy(y, k1, V::HALF));
            let k3 = self.deriv(x, axpy(y, k2, V::HALF));
            let k4 = self.deriv(x, axpy(y, k3, V::ONE));
            let mut next = y;
            let mut i = 0;
            while i < 4 {
                let sum = k2[i].mul_adde(V::TWO, k1[i]) + k3[i].mul_adde(V::TWO, k4[i]);
                next[i] = sum.mul_adde(sixth, y[i]);
                i += 1;
            }
            self.y = flush_n::<V, P, 4>(next);
            m += 1;
        }
        self.y[3]
    }

    #[inline(always)]
    fn reset(&mut self) {
        RkLadder::reset(self);
    }
}
