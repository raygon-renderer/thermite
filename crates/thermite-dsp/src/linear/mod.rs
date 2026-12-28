//! Linear time-invariant systems in state-space form, and their evaluation with time in
//! lanes.
//!
//! A system of order `K` with `I` inputs and `O` outputs is
//!
//! ```math
//! x[n + 1] = A x[n] + B u[n], \qquad y[n] = C x[n] + D u[n],
//! ```
//!
//! with state `x` of `K` values. Filters that are linear and time-invariant between
//! coefficient changes (state-variable, biquad, first-order sections) describe each lane
//! as a [`StateSpace`] through [`LinearSystem`], in the coordinates of their own state, so
//! a stream can move between a voice-parallel filter and a [`BlockLti`] without a glitch.

mod block;

pub use block::BlockLti;

use thermite::generic_array::typenum::U1;
use thermite::generic_array::{ArrayLength, GenericArray};
use thermite::prelude::*;

/// The matrices of a linear time-invariant system: order `K`, `I` inputs, `O` outputs.
///
/// The transition is stored as `$A - I$` (the delta-operator form,
/// `$x[n + 1] = x[n] + (A - I) x[n] + B u[n]$`): at low frequencies `A` is within
/// rounding of `I`, and storing `A` itself would round away the small change that moves
/// the state. Row-major: `a_delta[i][j]` is the weight of state `j` in the change of state
/// `i`, `b[i][j]` of input `j` in state `i`, `c[i][j]` of state `j` in output `i`,
/// `d[i][j]` of input `j` in output `i`.
#[derive(Debug, Clone, PartialEq)]
pub struct StateSpace<E, K: ArrayLength, I: ArrayLength = U1, O: ArrayLength = U1> {
    /// State transition minus the identity, `$A - I$`, `K x K`.
    pub a_delta: GenericArray<GenericArray<E, K>, K>,
    /// Input to state, `K x I`.
    pub b: GenericArray<GenericArray<E, I>, K>,
    /// State to output, `O x K`.
    pub c: GenericArray<GenericArray<E, K>, O>,
    /// Input to output (feedthrough), `O x I`.
    pub d: GenericArray<GenericArray<E, I>, O>,
}

#[thermite::no_panic_all]
impl<E: Element, K: ArrayLength, I: ArrayLength, O: ArrayLength> Default for StateSpace<E, K, I, O> {
    /// All-zero matrices.
    fn default() -> Self {
        Self {
            a_delta: GenericArray::default(),
            b: GenericArray::default(),
            c: GenericArray::default(),
            d: GenericArray::default(),
        }
    }
}

/// A voice-parallel filter whose lanes are linear time-invariant systems with one input.
///
/// [`system`](Self::system) and [`state`](Self::state) use the filter's own state
/// coordinates, so a state read here and written to another realization of the same
/// system (a [`BlockLti`], or back) continues the signal exactly up to rounding.
pub trait LinearSystem<V: FloatVector> {
    /// State size.
    type Order: ArrayLength;
    /// Number of outputs.
    type Outputs: ArrayLength;

    /// Lane `lane`'s system at the current coefficients.
    fn system(&self, lane: usize) -> StateSpace<V::Element, Self::Order, U1, Self::Outputs>;

    /// Lane `lane`'s state.
    fn state(&self, lane: usize) -> GenericArray<V::Element, Self::Order>;

    /// Replaces lane `lane`'s state.
    fn set_state(&mut self, lane: usize, x: GenericArray<V::Element, Self::Order>);
}

#[thermite::no_panic_all]
impl<E: FloatElement, K: ArrayLength, O: ArrayLength> StateSpace<E, K, U1, O> {
    /// The steady state for a unit constant input, and the steady outputs: the solution
    /// of `$(A - I) x = -B$` (in the stored delta form, so no cancellation against `I` for
    /// poles near `z = 1`), then `$C x + D$`. Scale both by the input level.
    ///
    /// Gaussian elimination with partial pivoting. For a pole at `z = 1` (an integrator)
    /// `$A - I$` is singular and the result is not finite.
    pub fn steady_state(&self) -> (GenericArray<E, K>, GenericArray<E, O>) {
        let k_n = K::USIZE;
        let abs = |v: E| if v < E::ZERO { -v } else { v };
        let mut m = self.a_delta.clone();
        let mut x: GenericArray<E, K> = GenericArray::default();
        for i in 0..k_n {
            x[i] = -self.b[i][0];
        }
        for col in 0..k_n {
            let mut piv = col;
            for r in col + 1..k_n {
                if abs(m[r][col]) > abs(m[piv][col]) {
                    piv = r;
                }
            }
            m.swap(col, piv);
            x.swap(col, piv);
            for r in col + 1..k_n {
                let f = m[r][col] / m[col][col];
                for c in col..k_n {
                    m[r][c] = (-f).mul_add(m[col][c], m[r][c]);
                }
                x[r] = (-f).mul_add(x[col], x[r]);
            }
        }
        for i in (0..k_n).rev() {
            let mut s = x[i];
            for j in i + 1..k_n {
                s = (-m[i][j]).mul_add(x[j], s);
            }
            x[i] = s / m[i][i];
        }
        let mut y: GenericArray<E, O> = GenericArray::default();
        for o in 0..O::USIZE {
            let mut s = self.d[o][0];
            for j in 0..k_n {
                s = self.c[o][j].mul_add(x[j], s);
            }
            y[o] = s;
        }
        (x, y)
    }
}
