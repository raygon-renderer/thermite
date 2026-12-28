//! Portamento: pitch glides between notes.

use thermite::math::policy::Policy;
use thermite::prelude::*;

use thermite_dsp::node::Node;

/// Portamento per lane: when a lane gets a new pitch with gliding enabled, its output
/// moves from where it is to the new pitch over `time` seconds. With `u` the elapsed
/// share of the glide, the share still to go is `$(1 - u) / (1 + (k - 1) u)$`: linear in
/// pitch (semitones or octaves, so exponential in Hz) for `curve = k = 1`, faster at
/// first and settling more gently for larger `k`. Without gliding it jumps.
///
/// Legato portamento (glide only between overlapping notes) is the caller's choice per
/// note: pass the lanes whose gate was already high as the glide mask to
/// [`set_target`](Self::set_target). As a [`Node`] the input is ignored.
#[derive(Debug, Clone, Copy)]
pub struct Portamento<V> {
    from: V,
    to: V,
    u: V,
    du: V,
    out: V,
    /// Curve exponent `k` (1 = linear in pitch).
    pub curve: V,
}

#[thermite::no_panic_all]
impl<V: FloatVector> Portamento<V> {
    /// Glides of `time` seconds (per lane, `> 0`), starting at `pitch`.
    #[inline(always)]
    pub fn new(sample_rate: V, time: V, pitch: V) -> Self {
        Self {
            from: pitch,
            to: pitch,
            u: V::ONE,
            du: V::ONE / (time * sample_rate),
            out: pitch,
            curve: V::ONE,
        }
    }

    /// Changes the glide time for glides started from now on.
    #[inline(always)]
    pub fn set_time(&mut self, sample_rate: V, time: V) {
        self.du = V::ONE / (time * sample_rate);
    }

    /// New target `pitch` for the lanes in `m`. Those also in `glide` glide from their
    /// current output, the rest jump.
    #[inline(always)]
    pub fn set_target(&mut self, m: V::Mask, pitch: V, glide: V::Mask) {
        let g = m & glide;
        let jump = m & !glide;
        self.from = g.select(self.out, jump.select(pitch, self.from));
        self.to = m.select(pitch, self.to);
        self.u = g.select(V::ZERO, jump.select(V::ONE, self.u));
        self.out = jump.select(pitch, self.out);
    }

    /// The current pitch.
    #[inline(always)]
    pub fn value(&self) -> V {
        self.out
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> Node<V> for Portamento<V> {
    const LATENCY: usize = 6;
    const FMA_OPS: usize = 6;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, _: V) -> V {
        self.u = (self.u + self.du).min(V::ONE);
        let rest = V::ONE - self.u;
        let shaped = rest / self.curve.mul_adde(self.u, V::ONE - self.u);
        self.out = shaped.mix(self.to, self.from);
        self.out
    }

    /// Ends every glide at its target.
    #[inline(always)]
    fn reset(&mut self) {
        (self.u, self.out, self.from) = (V::ONE, self.to, self.to);
    }
}
