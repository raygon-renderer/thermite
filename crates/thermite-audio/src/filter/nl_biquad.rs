//! Biquads with a saturator inside the recursion.

use thermite::math::policy::Policy;
use thermite::prelude::*;

use thermite_dsp::filter::BiquadCoefs;
use thermite_dsp::math::flush_n;
use thermite_dsp::node::Node;

/// Where a [`NlBiquad`]'s saturator sits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NlPlacement {
    /// On each state update: `$z_1 = f(z_2 + b_1 x - a_1 y)$`, `$z_2 = f(b_2 x - a_2 y)$`.
    /// Large states shrink the effective poles toward 0, so loud signals lose resonance.
    States,
    /// On the output in both feedback taps: `$z_1 = z_2 + b_1 x - a_1 f(y)$`, `$z_2 = b_2
    /// x - a_2 f(y)$`. The zeros stay put and the poles' angle rises with level, a
    /// level-dependent cutoff.
    Feedback,
}

/// Transposed direct form II biquad (`$y = b_0 x + z_1$`) with a saturator `S` inside
/// the recursion, after J. Chowdhury, "Stable Structures for Nonlinear Biquad Filters"
/// (DAFx 2020). The filter is stable whenever the linear biquad is and `$|S'| \le 1$`
/// everywhere ([`Tanh`](crate::shape::Tanh) at unit hardness, a hard clip,
/// [`CubicClip`](crate::shape::CubicClip)). A shaper steeper than 1 voids the guarantee.
/// With a linear `S` it is the plain biquad.
#[derive(Debug, Clone, Copy)]
pub struct NlBiquad<V, S> {
    /// Coefficients, replaceable between samples.
    pub coefs: BiquadCoefs<V>,
    /// The saturator.
    pub shaper: S,
    /// Where the saturator sits.
    pub placement: NlPlacement,
    z1: V,
    z2: V,
}

#[thermite::no_panic_all]
impl<V: FloatVector, S> NlBiquad<V, S> {
    /// A section at rest.
    #[inline(always)]
    pub fn new(coefs: BiquadCoefs<V>, shaper: S, placement: NlPlacement) -> Self {
        Self {
            coefs,
            shaper,
            placement,
            z1: V::ZERO,
            z2: V::ZERO,
        }
    }
}

impl<V: FloatVector, S: Node<V>> Node<V> for NlBiquad<V, S> {
    const LATENCY: usize = 8 + 2 * S::LATENCY + 20;
    const FMA_OPS: usize = 6 + 2 * S::FMA_OPS;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        let c = &self.coefs;
        let y = c.b0.mul_adde(x, self.z1);
        let (z1, z2) = match self.placement {
            NlPlacement::States => {
                let z1 = self.shaper.tick_p::<P>(c.a1.nmul_adde(y, c.b1.mul_adde(x, self.z2)));
                let z2 = self.shaper.tick_p::<P>(c.a2.nmul_adde(y, c.b2 * x));
                (z1, z2)
            }
            NlPlacement::Feedback => {
                let fy = self.shaper.tick_p::<P>(y);
                (c.a1.nmul_adde(fy, c.b1.mul_adde(x, self.z2)), c.a2.nmul_adde(fy, c.b2 * x))
            }
        };
        [self.z1, self.z2] = flush_n::<V, P, 2>([z1, z2]);
        y
    }

    #[inline(always)]
    fn reset(&mut self) {
        (self.z1, self.z2) = (V::ZERO, V::ZERO);
        self.shaper.reset();
    }
}
