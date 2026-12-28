//! Recursive quadrature oscillator.

use thermite::math::TranscendentalMath;
use thermite::math::policy::Policy;
use thermite::prelude::*;

use crate::node::Node;

/// Sine and cosine at a fixed frequency by rotating a unit vector one step per sample:
/// `$(c, s) \leftarrow (c \cos\omega - s \sin\omega,\ s \cos\omega + c \sin\omega)$`,
/// four multiplies instead of a sine per sample. Rounding makes the radius drift, so
/// every sample it is pulled back by the first-order correction `$g = (3 - c^2 - s^2) /
/// 2$` (one Newton step toward `$1 / \sqrt{c^2 + s^2}$`), which keeps it within a few
/// ulps of 1 indefinitely.
///
/// [`tick_iq`](Self::tick_iq) returns both outputs (an analytic signal, for frequency
/// shifters and single-sideband modulation). As a [`Node`] it outputs the sine and
/// ignores its input. Frequency changes ([`set_hz`](Self::set_hz)) keep the phase.
#[derive(Debug, Clone, Copy)]
pub struct Quadrature<V> {
    c: V,
    s: V,
    cw: V,
    sw: V,
    c0: V,
    s0: V,
}

#[thermite::no_panic_all]
impl<V: TranscendentalMath> Quadrature<V> {
    /// An oscillator at `hz` Hz starting at `phase` cycles: `(cos 2 pi phase, sin 2 pi
    /// phase)`.
    #[inline(always)]
    pub fn new(sample_rate: V, hz: V, phase: V) -> Self {
        let (s, c) = ((phase + phase) * V::PI).sin_cos();
        let mut q = Self {
            c,
            s,
            cw: V::ONE,
            sw: V::ZERO,
            c0: c,
            s0: s,
        };
        q.set_hz(sample_rate, hz);
        q
    }

    /// Changes the frequency, keeping the phase.
    #[inline(always)]
    pub fn set_hz(&mut self, sample_rate: V, hz: V) {
        (self.sw, self.cw) = (V::TAU * hz / sample_rate).sin_cos();
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> Quadrature<V> {
    /// The current `(cos, sin)`, then one step.
    #[inline(always)]
    pub fn tick_iq(&mut self) -> (V, V) {
        let (c, s) = (self.c, self.s);
        let cn = c.mul_sube(self.cw, s * self.sw);
        let sn = s.mul_adde(self.cw, c * self.sw);
        let g = (V::ONE + V::TWO - cn.mul_adde(cn, sn * sn)) * V::HALF;
        (self.c, self.s) = (cn * g, sn * g);
        (c, s)
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> Node<V> for Quadrature<V> {
    // c, s -> rotation FMA -> radius -> scale.
    const LATENCY: usize = 16;
    const FMA_OPS: usize = 8;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, _: V) -> V {
        self.tick_iq().1
    }

    #[inline(always)]
    fn reset(&mut self) {
        (self.c, self.s) = (self.c0, self.s0);
    }
}
