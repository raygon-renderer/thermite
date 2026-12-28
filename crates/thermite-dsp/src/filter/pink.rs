//! Paul Kellett's pinking filter.

use thermite::math::policy::Policy;
use thermite::prelude::*;

use crate::math::flush;
use crate::node::Node;

/// Pinking filter (3 dB per octave lowpass) for turning white noise pink:
/// Paul Kellett's refined method, within 0.05 dB of the ideal slope above
/// 9.2 Hz at 44.1 kHz. The coefficients are fixed for 44.1 kHz.
#[derive(Debug, Clone, Copy)]
pub struct Pinkpass<V> {
    b: [V; 7],
}

#[thermite::no_panic_all]
impl<V: FloatVector> Default for Pinkpass<V> {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> Pinkpass<V> {
    /// A filter at rest.
    #[inline(always)]
    pub fn new() -> Self {
        Self { b: [V::ZERO; 7] }
    }

    /// Clears the state.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.b = [V::ZERO; 7];
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> Node<V> for Pinkpass<V> {
    // Each b[i] -> b[i] is one FMA, six one-poles of mul + FMA, then the output sum.
    const LATENCY: usize = 4;
    const FMA_OPS: usize = 15;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        use thermite::const_splat;

        // Kellett's six one-pole sections: b[i] = pole[i] b[i] + gain[i] x.
        let pole: [V; 6] = [
            const_splat!(ratio <V::Element>: 99886 / 100000),
            const_splat!(ratio <V::Element>: 99332 / 100000),
            const_splat!(ratio <V::Element>: 969 / 1000),
            const_splat!(ratio <V::Element>: 8665 / 10000),
            const_splat!(ratio <V::Element>: 55 / 100),
            const_splat!(ratio <V::Element>: -7616 / 10000),
        ];
        let gain: [V; 6] = [
            const_splat!(ratio <V::Element>: 555179 / 10000000),
            const_splat!(ratio <V::Element>: 750759 / 10000000),
            const_splat!(ratio <V::Element>: 153852 / 1000000),
            const_splat!(ratio <V::Element>: 3104856 / 10000000),
            const_splat!(ratio <V::Element>: 5329522 / 10000000),
            const_splat!(ratio <V::Element>: -16898 / 1000000),
        ];
        let direct: V = const_splat!(ratio <V::Element>: 5362 / 10000);
        let delayed: V = const_splat!(ratio <V::Element>: 115926 / 1000000);
        let scale: V = const_splat!(ratio <V::Element>: 115830421 / 1000000000);

        let b = &mut self.b;
        for i in 0..6 {
            b[i] = flush::<V, P>(pole[i].mul_adde(b[i], x * gain[i]));
        }
        let sum = (b[0] + b[1]) + (b[2] + b[3]) + (b[4] + b[5]) + direct.mul_adde(x, b[6]);
        b[6] = x * delayed;
        sum * scale
    }

    #[inline(always)]
    fn reset(&mut self) {
        Pinkpass::reset(self);
    }
}
