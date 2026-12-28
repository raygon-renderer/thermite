//! A single-input, single-output linear system run with time in lanes.

use thermite::generic_array::{ArrayLength, GenericArray};
use thermite::math::policy::Policy;
use thermite::prelude::*;

use thermite::generic_array::typenum::U1;

use super::{LinearSystem, StateSpace};
use crate::math::flush;
use crate::node::StreamNode;
use crate::policy::DefaultDspPolicy;

/// One stream through a linear time-invariant system of order `K`, `W::LANES`
/// consecutive samples per vector.
///
/// For a block of `T = W::LANES` inputs `u` and the incoming state `x`, every output and
/// the outgoing state are fixed linear maps:
///
/// ```math
/// y[t] = C A^t x + \sum_{j \le t} h[t - j]\, u[j], \qquad
/// x' = A^T x + \sum_{j < T} A^{T - 1 - j} B\, u[j],
/// ```
///
/// with impulse response `$h[0] = D$`, `$h[m] = C A^{m - 1} B$`. Their coefficients are
/// computed once per [`set_system`](Self::set_system), so a block costs `K + T` vector
/// FMAs for the outputs and `K` horizontal sums for the state, and only the state passes
/// from one block to the next. Results match the sample-at-a-time recursion up to
/// rounding, not bit for bit.
///
/// Coefficients are fixed between `set_system` calls, which each cost about `T (2 K + 1)`
/// multiply-adds per output plus `K^3 T` for `$A^T$`: change them at block rate.
#[derive(Debug, Clone)]
pub struct BlockLti<W: FloatVector, K: ArrayLength> {
    /// Lane `t` of entry `k` is `$(C A^t)_k$`.
    obs: GenericArray<W, K>,
    /// Lane `t` of entry `j` is `$h[t - j]$` (0 for `t < j`).
    toe: GenericArray<W, W::Lanes>,
    /// Lane `j` of entry `k` is `$(A^{T - 1 - j} B)_k$`.
    reach: GenericArray<W, K>,
    /// `$A^T - I$`, each entry splatted: the state moves by `$(A^T - I) x$` plus the
    /// input's share, so near DC the small change is not lost against `x` itself.
    at: GenericArray<GenericArray<W, K>, K>,
    /// The state, each entry splatted.
    x: GenericArray<W, K>,
    /// The steady state for a unit constant input.
    dc_state: GenericArray<W::Element, K>,
    /// The steady output for a unit constant input (the DC gain).
    dc_gain: W::Element,
}

#[thermite::no_panic_all]
impl<W: FloatVector, K: ArrayLength> BlockLti<W, K> {
    /// The system `sys` at rest.
    // RULE ZERO: construction only; scalar element math in `set_system`.
    pub fn new(sys: &StateSpace<W::Element, K>) -> Self {
        let mut f = Self {
            obs: GenericArray::default(),
            toe: GenericArray::default(),
            reach: GenericArray::default(),
            at: GenericArray::default(),
            x: GenericArray::default(),
            dc_state: GenericArray::default(),
            dc_gain: W::Element::ZERO,
        };
        f.set_system(sys);
        f
    }

    /// Lane `lane` of a voice-parallel filter, coefficients and state, so the stream
    /// continues where that lane left off.
    // RULE ZERO: construction only; one lane extract per state entry.
    #[may_panic]
    pub fn from_lane<V, F>(f: &F, lane: usize) -> Self
    where
        V: FloatVector<Element = W::Element>,
        F: LinearSystem<V, Order = K, Outputs = U1>,
    {
        let mut b = Self::new(&f.system(lane));
        b.set_state(&f.state(lane));
        b
    }

    /// Replaces the system, keeping the state (in the new system's coordinates).
    // RULE ZERO: scalar element math on `GenericArray`s, then the dispatched
    // `pack_system`; no `W` arithmetic.
    pub fn set_system(&mut self, sys: &StateSpace<W::Element, K>) {
        let (t_n, k_n) = (W::LANES, K::USIZE);
        let zero = W::Element::ZERO;
        let dlt = &sys.a_delta;

        let mut obs: GenericArray<GenericArray<W::Element, W::Lanes>, K> = GenericArray::default();
        let mut reach: GenericArray<GenericArray<W::Element, W::Lanes>, K> = GenericArray::default();
        let mut h: GenericArray<W::Element, W::Lanes> = GenericArray::default();

        // row = C A^t.
        let mut row: GenericArray<W::Element, K> = sys.c[0].clone();
        for t in 0..t_n {
            for k in 0..k_n {
                obs[k][t] = row[k];
            }
            let mut next: GenericArray<W::Element, K> = GenericArray::default();
            for j in 0..k_n {
                let mut s = row[j];
                for i in 0..k_n {
                    s = row[i].mul_add(dlt[i][j], s);
                }
                next[j] = s;
            }
            row = next;
        }

        // col = A^m B.
        let mut col: GenericArray<W::Element, K> = GenericArray::default();
        for k in 0..k_n {
            col[k] = sys.b[k][0];
        }
        h[0] = sys.d[0][0];
        for m in 0..t_n {
            for k in 0..k_n {
                reach[k][t_n - 1 - m] = col[k];
            }
            if m + 1 < t_n {
                let mut s = zero;
                for k in 0..k_n {
                    s = sys.c[0][k].mul_add(col[k], s);
                }
                h[m + 1] = s;
            }
            let mut next: GenericArray<W::Element, K> = GenericArray::default();
            for i in 0..k_n {
                let mut s = col[i];
                for j in 0..k_n {
                    s = dlt[i][j].mul_add(col[j], s);
                }
                next[i] = s;
            }
            col = next;
        }

        // p = A^T - I, by E_{t+1} = D + E_t + D E_t with D = A - I: near DC, A^T is within
        // rounding of I, and rounding A^T itself would lose the change that moves the state.
        let mut p: GenericArray<GenericArray<W::Element, K>, K> = GenericArray::default();
        for _ in 0..t_n {
            let mut next: GenericArray<GenericArray<W::Element, K>, K> = GenericArray::default();
            for i in 0..k_n {
                for j in 0..k_n {
                    let mut s = dlt[i][j] + p[i][j];
                    for l in 0..k_n {
                        s = dlt[i][l].mul_add(p[l][j], s);
                    }
                    next[i][j] = s;
                }
            }
            p = next;
        }

        pack_system::<W, K>(self, &obs, &reach, &h, &p);
        let (xs, ys) = sys.steady_state();
        self.dc_state = xs;
        self.dc_gain = ys[0];
    }

    /// The state.
    #[inline(always)]
    pub fn state(&self) -> GenericArray<W::Element, K> {
        let mut x: GenericArray<W::Element, K> = GenericArray::default();
        for k in 0..K::USIZE {
            x[k] = self.x[k].extractv(0);
        }
        x
    }

    /// Replaces the state.
    #[inline(always)]
    pub fn set_state(&mut self, x: &GenericArray<W::Element, K>) {
        for k in 0..K::USIZE {
            self.x[k] = W::splat(x[k]);
        }
    }

    /// Sets the steady state for a constant input `u` (as if `u` had always been the
    /// input) and returns the steady output, the DC gain times `u`: a stream starting at
    /// a nonzero level then has no start-up transient. Not finite for a pole at `z = 1`.
    #[inline(always)]
    pub fn settle(&mut self, u: W::Element) -> W::Element {
        for k in 0..K::USIZE {
            self.x[k] = W::splat(self.dc_state[k] * u);
        }
        self.dc_gain * u
    }

    /// Clears the state, keeping the system.
    #[inline(always)]
    pub fn reset(&mut self) {
        for k in 0..K::USIZE {
            self.x[k] = W::ZERO;
        }
    }

    /// Filters `input` into `output`, both a whole number of vectors long
    /// ([`StreamNode::process`] filters in place).
    ///
    /// # Panics
    ///
    /// If the lengths differ or are not multiples of `W::LANES`.
    #[inline(always)]
    #[may_panic]
    pub fn process_into(&mut self, input: &[W::Element], output: &mut [W::Element]) {
        self.process_into_p::<DefaultDspPolicy>(input, output);
    }

    /// [`process_into`](Self::process_into) with denormals flushed from the state as `P`
    /// says.
    #[inline(always)]
    #[may_panic]
    pub fn process_into_p<P: Policy>(&mut self, input: &[W::Element], output: &mut [W::Element]) {
        output.copy_from_slice(input);
        run_p::<W, K, P>(self, output);
    }
}

#[thermite::no_panic_all]
impl<W: FloatVector, K: ArrayLength> StreamNode<W> for BlockLti<W, K> {
    // `run_p` asserts whole vectors.
    #[inline(always)]
    #[may_panic]
    fn process_p<P: Policy>(&mut self, buf: &mut [W::Element]) {
        run_p::<W, K, P>(self, buf);
    }

    #[inline(always)]
    fn reset(&mut self) {
        BlockLti::reset(self);
    }
}

#[thermite::dispatch(W, outline)]
fn run_p<W: FloatVector, K: ArrayLength, P: Policy>(f: &mut BlockLti<W, K>, buf: &mut [W::Element]) {
    let (t_n, k_n) = (W::LANES, K::USIZE);
    assert!(buf.len().is_multiple_of(t_n), "length is not whole vectors");

    let mut x = f.x.clone();
    let mut n = 0;
    while n < buf.len() {
        // SAFETY: `n + t_n <= buf.len()`. Every read of this block (the vector and the
        // broadcasts) comes before its output is stored over it.
        let u = unsafe { W::load(buf.as_ptr().add(n)) };

        // Four accumulators so the Toeplitz FMAs do not form one long chain.
        let mut acc = [W::ZERO; 4];
        for k in 0..k_n {
            acc[k & 3] = f.obs[k].mul_adde(x[k], acc[k & 3]);
        }
        for j in 0..t_n {
            // SAFETY: as above, `n + j < buf.len()`.
            let uj = W::splat(unsafe { *buf.get_unchecked(n + j) });
            acc[(k_n + j) & 3] = f.toe[j].mul_adde(uj, acc[(k_n + j) & 3]);
        }
        let y = (acc[0] + acc[1]) + (acc[2] + acc[3]);
        // SAFETY: as above.
        unsafe { y.store(buf.as_mut_ptr().add(n)) };

        let mut next: GenericArray<W, K> = GenericArray::default();
        for k in 0..k_n {
            let mut s = W::splat((f.reach[k] * u).sum_elements());
            for i in 0..k_n {
                s = f.at[k][i].mul_adde(x[i], s);
            }
            next[k] = flush::<W, P>(x[k] + s);
        }
        x = next;
        n += t_n;
    }
    f.x = x;
}

/// Packs the block matrices of [`BlockLti::set_system`] into vectors: the impulse
/// response's Toeplitz columns, the observability and reachability rows, and `A^T`
/// broadcast.
#[thermite::dispatch(W, outline)]
#[thermite::no_panic]
fn pack_system<W: FloatVector, K: ArrayLength>(
    f: &mut BlockLti<W, K>,
    obs: &GenericArray<GenericArray<W::Element, W::Lanes>, K>,
    reach: &GenericArray<GenericArray<W::Element, W::Lanes>, K>,
    h: &GenericArray<W::Element, W::Lanes>,
    p: &GenericArray<GenericArray<W::Element, K>, K>,
) {
    let (t_n, k_n) = (W::LANES, K::USIZE);
    let mut lane: GenericArray<W::Element, W::Lanes> = GenericArray::default();
    for j in 0..t_n {
        for t in 0..t_n {
            lane[t] = if t >= j { h[t - j] } else { W::Element::ZERO };
        }
        f.toe[j] = W::from_slice(&lane);
    }
    for k in 0..k_n {
        f.obs[k] = W::from_slice(&obs[k]);
        f.reach[k] = W::from_slice(&reach[k]);
        for j in 0..k_n {
            f.at[k][j] = W::splat(p[k][j]);
        }
    }
}
