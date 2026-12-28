//! FIR filters.

use thermite::math::policy::Policy;
use thermite::prelude::*;

use crate::node::Node;

/// `N`-tap FIR filter: a shift register `v` of the last `N` inputs
/// (newest last) and `out = sum_i w[i] v[i]`, so `w[N - 1]` weights the current input
/// and `w[0]` the oldest. Weights are per lane.
#[derive(Debug, Clone, Copy)]
pub struct Fir<V, const N: usize> {
    /// Weights per lane, oldest input first.
    pub weights: [V; N],
    v: [V; N],
}

#[thermite::no_panic_all]
impl<V: FloatVector, const N: usize> Fir<V, N> {
    /// A filter at rest with `weights` (oldest input first).
    #[inline(always)]
    pub fn new(weights: [V; N]) -> Self {
        Self {
            weights,
            v: [V::ZERO; N],
        }
    }

    /// Clears the input history.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.v = [V::ZERO; N];
    }
}

/// The symmetric 3-tap lowpass `(beta, alpha, beta)` with
/// `alpha = (gain + 1) / 2`, `beta = (1 - alpha) / 2`. Unit gain at DC and `gain` at
/// Nyquist, monotonic when `gain < 1`.
#[inline(always)]
#[thermite::no_panic]
pub fn fir3<V: FloatVector>(gain: V) -> Fir<V, 3> {
    let alpha = (gain + V::ONE) * V::HALF;
    let beta = (V::ONE - alpha) * V::HALF;
    Fir::new([beta, alpha, beta])
}

#[thermite::no_panic_all]
impl<V: FloatVector, const N: usize> Node<V> for Fir<V, N> {
    // No recurrence: the shift register only moves values.
    const LATENCY: usize = 1;
    const FMA_OPS: usize = N;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        for i in 1..N {
            self.v[i - 1] = self.v[i];
        }
        self.v[N - 1] = x;
        let mut out = V::ZERO;
        for i in 0..N {
            out = self.weights[i].mul_adde(self.v[i], out);
        }
        out
    }

    #[inline(always)]
    fn reset(&mut self) {
        Fir::reset(self);
    }
}
