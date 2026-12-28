//! 90-degree phase-difference network and the single-sideband frequency shifter.

use thermite::const_splat;
use thermite::math::TranscendentalMath;
use thermite::math::policy::Policy;
use thermite::prelude::*;

use crate::math::flush_n;
use crate::oscillator::Quadrature;

/// Second-order allpass sections `$\frac{a^2 - z^{-2}}{1 - a^2 z^{-2}}$`, run as
/// `$y_n = a^2 (x_n + y_{n-2}) - x_{n-2}$`.
#[derive(Debug, Clone, Copy)]
struct Branch<V> {
    g: [V; 4],
    x1: [V; 4],
    x2: [V; 4],
    y1: [V; 4],
    y2: [V; 4],
}

#[thermite::no_panic_all]
impl<V: FloatVector> Branch<V> {
    #[inline(always)]
    fn new(a: [V; 4]) -> Self {
        Self {
            g: [a[0] * a[0], a[1] * a[1], a[2] * a[2], a[3] * a[3]],
            x1: [V::ZERO; 4],
            x2: [V::ZERO; 4],
            y1: [V::ZERO; 4],
            y2: [V::ZERO; 4],
        }
    }

    #[inline(always)]
    fn tick<P: Policy>(&mut self, x: V) -> V {
        let mut v = x;
        let mut i = 0;
        while i < 4 {
            let y = self.g[i].mul_sube(v + self.y2[i], self.x2[i]);
            self.x2[i] = self.x1[i];
            self.x1[i] = v;
            self.y2[i] = self.y1[i];
            self.y1[i] = y;
            v = y;
            i += 1;
        }
        self.y1 = flush_n::<V, P, 4>(self.y1);
        v
    }

    #[inline(always)]
    fn reset(&mut self) {
        (self.x1, self.x2, self.y1, self.y2) = ([V::ZERO; 4], [V::ZERO; 4], [V::ZERO; 4], [V::ZERO; 4]);
    }
}

/// Hilbert transformer: two allpass branches whose phases differ by 90 degrees, giving
/// the in-phase and quadrature parts of the analytic signal. O. Niemitalo's
/// eighth-order design ("Hilbert transform", <https://yehar.com/blog/?p=368>): four
/// second-order sections per branch plus one sample of delay on the quadrature branch.
/// The phase difference is within 0.7 degrees of 90 from 0.03 to 0.97 of Nyquist.
///
/// [`tick`](Self::tick) returns `(i, q)` with `q` lagging `i` by 90 degrees, so `$i + j
/// q$` holds only positive frequencies (a cosine in gives `$e^{j(\omega n + \phi)}$`
/// out). Both parts have unit gain and share the same frequency-dependent phase.
#[derive(Debug, Clone, Copy)]
pub struct Hilbert<V> {
    i: Branch<V>,
    q: Branch<V>,
    q_delay: V,
}

#[thermite::no_panic_all]
impl<V: FloatVector> Hilbert<V> {
    /// A transformer at rest.
    #[inline(always)]
    pub fn new() -> Self {
        Self {
            i: Branch::new([
                const_splat!(ratio <V::Element>: 4021921162426 / 10000000000000),
                const_splat!(ratio <V::Element>: 8561710882420 / 10000000000000),
                const_splat!(ratio <V::Element>: 9722909545651 / 10000000000000),
                const_splat!(ratio <V::Element>: 9952884791278 / 10000000000000),
            ]),
            q: Branch::new([
                const_splat!(ratio <V::Element>: 6923878 / 10000000),
                const_splat!(ratio <V::Element>: 9360654322959 / 10000000000000),
                const_splat!(ratio <V::Element>: 9882295226860 / 10000000000000),
                const_splat!(ratio <V::Element>: 9987488452737 / 10000000000000),
            ]),
            q_delay: V::ZERO,
        }
    }

    /// One sample: the in-phase and quadrature outputs.
    #[inline(always)]
    pub fn tick<P: Policy>(&mut self, x: V) -> (V, V) {
        let i = self.i.tick::<P>(x);
        let q = self.q_delay;
        self.q_delay = self.q.tick::<P>(x);
        (i, q)
    }

    /// Clears the state.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.i.reset();
        self.q.reset();
        self.q_delay = V::ZERO;
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> Default for Hilbert<V> {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

/// Single-sideband (Bode) frequency shifter: every component of the input moves by
/// `shift` Hz (not by a ratio, so harmonics become inharmonic). With `(i, q)` from a
/// [`Hilbert`] and a [`Quadrature`] oscillator `(cos, sin)` at the shift, the upper
/// sideband is `i cos - q sin` and the lower `i cos + q sin`. A negative shift moves
/// down. The unwanted sideband is suppressed by the Hilbert pair's phase accuracy
/// (about 44 dB inside 0.03...0.97 of Nyquist).
#[derive(Debug, Clone, Copy)]
pub struct FrequencyShifter<V> {
    hilbert: Hilbert<V>,
    osc: Quadrature<V>,
}

#[thermite::no_panic_all]
impl<V: TranscendentalMath> FrequencyShifter<V> {
    /// A shifter by `shift` Hz per lane.
    #[inline(always)]
    pub fn new(sample_rate: V, shift: V) -> Self {
        Self {
            hilbert: Hilbert::new(),
            osc: Quadrature::new(sample_rate, shift, V::ZERO),
        }
    }

    /// Changes the shift, keeping the oscillator's phase.
    #[inline(always)]
    pub fn set_shift(&mut self, sample_rate: V, shift: V) {
        self.osc.set_hz(sample_rate, shift);
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> FrequencyShifter<V> {
    /// One sample: the input shifted up and down, `(up, down)`.
    #[inline(always)]
    pub fn tick_both<P: Policy>(&mut self, x: V) -> (V, V) {
        let (i, q) = self.hilbert.tick::<P>(x);
        let (c, s) = self.osc.tick_iq();
        let ic = i * c;
        (q.nmul_adde(s, ic), q.mul_adde(s, ic))
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> crate::node::Node<V> for FrequencyShifter<V> {
    const LATENCY: usize = 30;
    const FMA_OPS: usize = 30;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        self.tick_both::<P>(x).0
    }

    #[inline(always)]
    fn reset(&mut self) {
        self.hilbert.reset();
        crate::node::Node::reset(&mut self.osc);
    }
}
