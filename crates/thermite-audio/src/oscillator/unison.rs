//! Detuned unison stacks of any oscillator.

use thermite::element::FloatElement;
use thermite::math::TranscendentalMathWithPolicy;
use thermite::math::policy::{DefaultPolicy, Policy};
use thermite::prelude::*;

use thermite_dsp::node::Node;
use crate::spatial::pan::pan_weights_p;

/// `U` copies of an oscillator per lane, detuned symmetrically and spread across the
/// stereo field: the "supersaw" stack. Each lane stays one note, and the unison voices are
/// the `U` oscillators in the struct, so nothing crosses lanes.
///
/// Voice `u` sits at position `$p_u = 2u / (U - 1) - 1$` (0 for `U = 1`), plays at `$f
/// \cdot 2^{p_u \cdot \text{spread} / 1200}$` (spread in cents to the outermost voice)
/// and is panned equal-power to `p_u * width` ([`pan_weights_p`]). Gains are scaled by
/// `$1 / \sqrt{U}$`, so uncorrelated voices sum to the level of one. Start the voices at
/// different phases (or random ones) to avoid a comb-filtered attack.
///
/// [`tick_stereo_p`](Self::tick_stereo_p) returns `(left, right)`. As a [`Node`] it
/// returns the unpanned mono sum (scaled the same way).
#[derive(Debug, Clone, Copy)]
pub struct Unison<V, O, const U: usize> {
    /// The voices, outermost-left first.
    pub voices: [O; U],
    ratio: [V; U],
    left: [V; U],
    right: [V; U],
    norm: V,
}

#[thermite::no_panic_all]
impl<V: TranscendentalMathWithPolicy, O, const U: usize> Unison<V, O, U> {
    /// A stack of `voices` detuned by `spread` cents (outermost voice) and panned across
    /// `width` (0 = mono, 1 = hard left to hard right).
    #[inline(always)]
    pub fn new(voices: [O; U], spread: V, width: V) -> Self {
        let mut stack = Self {
            voices,
            ratio: [V::ONE; U],
            left: [V::ZERO; U],
            right: [V::ZERO; U],
            norm: V::ONE / V::splat(<V::Element as FloatElement>::from_int(U as thermite::LargeInt)).sqrt(),
        };
        stack.set_spread(spread, width);
        stack
    }

    /// Voice `u`'s position in -1...1.
    #[inline(always)]
    fn position(u: usize) -> V {
        if U == 1 {
            return V::ZERO;
        }
        let num = V::splat(<V::Element as FloatElement>::from_int((2 * u) as thermite::LargeInt));
        let den = V::splat(<V::Element as FloatElement>::from_int((U - 1) as thermite::LargeInt));
        num / den - V::ONE
    }

    /// Changes the detune (cents to the outermost voice) and stereo width.
    #[inline(always)]
    pub fn set_spread(&mut self, spread: V, width: V) {
        let cents_per_octave: V = thermite::const_splat!(int <V::Element>: 1200);
        let mut u = 0;
        while u < U {
            let p = Self::position(u);
            self.ratio[u] = (p * spread / cents_per_octave).exp2_p::<DefaultPolicy>();
            let (l, r) = pan_weights_p::<V, DefaultPolicy>(p * width);
            (self.left[u], self.right[u]) = (l * self.norm, r * self.norm);
            u += 1;
        }
    }
}

impl<V: FloatVector, O: Node<V>, const U: usize> Unison<V, O, U> {
    /// One sample of every voice at base frequency `hz`, mixed to `(left, right)`.
    #[inline(always)]
    pub fn tick_stereo_p<P: Policy>(&mut self, hz: V) -> (V, V) {
        let (mut l, mut r) = (V::ZERO, V::ZERO);
        thermite::__unroll_small!(const for u < U {
            let y = self.voices[u].tick_p::<P>(hz * self.ratio[u]);
            l = self.left[u].mul_adde(y, l);
            r = self.right[u].mul_adde(y, r);
        });
        (l, r)
    }

    /// [`tick_stereo_p`](Self::tick_stereo_p) under the default policy.
    #[inline(always)]
    pub fn tick_stereo(&mut self, hz: V) -> (V, V) {
        self.tick_stereo_p::<crate::policy::DefaultAudioPolicy>(hz)
    }
}

impl<V: FloatVector, O: Node<V>, const U: usize> Node<V> for Unison<V, O, U> {
    const LATENCY: usize = O::LATENCY;
    const FMA_OPS: usize = U * (O::FMA_OPS + 2);

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, hz: V) -> V {
        let mut sum = V::ZERO;
        thermite::__unroll_small!(const for u < U {
            sum += self.voices[u].tick_p::<P>(hz * self.ratio[u]);
        });
        sum * self.norm
    }

    #[inline(always)]
    fn reset(&mut self) {
        thermite::__unroll_small!(const for u < U {
            self.voices[u].reset();
        });
    }
}
