//! Stream nodes: one signal, consecutive samples in the lanes of each vector.

use thermite::math::policy::Policy;
use thermite::prelude::*;

use super::Node;
use crate::policy::DefaultDspPolicy;

/// A processor for one stream whose vectors hold `W::LANES` consecutive samples.
///
/// The time-parallel counterpart of [`Node`], whose lanes are independent voices: a
/// recursion that is serial in time (a filter on one channel) can still fill every lane
/// by working a block at a time. Buffers are processed in place and must be a whole
/// number of vectors long. State carries over from one call to the next. A tuple runs
/// its nodes in series.
pub trait StreamNode<W: GenericVector> {
    /// Processes `buf` in place, with denormals and math functions under policy `P`.
    ///
    /// # Panics
    ///
    /// If `buf.len()` is not a multiple of `W::LANES`.
    fn process_p<P: Policy>(&mut self, buf: &mut [W::Element]);

    /// Clears the state, keeping the coefficients.
    fn reset(&mut self);

    /// [`process_p`](Self::process_p) under the default policy.
    #[inline(always)]
    fn process(&mut self, buf: &mut [W::Element]) {
        self.process_p::<DefaultDspPolicy>(buf);
    }
}

#[thermite::no_panic_all]
impl<W: GenericVector, A: StreamNode<W>, B: StreamNode<W>> StreamNode<W> for (A, B) {
    #[inline(always)]
    fn process_p<P: Policy>(&mut self, buf: &mut [W::Element]) {
        self.0.process_p::<P>(buf);
        self.1.process_p::<P>(buf);
    }

    #[inline(always)]
    fn reset(&mut self) {
        self.0.reset();
        self.1.reset();
    }
}

#[thermite::no_panic_all]
impl<W: GenericVector, A: StreamNode<W>, B: StreamNode<W>, C: StreamNode<W>> StreamNode<W> for (A, B, C) {
    #[inline(always)]
    fn process_p<P: Policy>(&mut self, buf: &mut [W::Element]) {
        self.0.process_p::<P>(buf);
        self.1.process_p::<P>(buf);
        self.2.process_p::<P>(buf);
    }

    #[inline(always)]
    fn reset(&mut self) {
        self.0.reset();
        self.1.reset();
        self.2.reset();
    }
}

#[thermite::no_panic_all]
impl<W: GenericVector, A: StreamNode<W>, B: StreamNode<W>, C: StreamNode<W>, D: StreamNode<W>> StreamNode<W>
    for (A, B, C, D)
{
    #[inline(always)]
    fn process_p<P: Policy>(&mut self, buf: &mut [W::Element]) {
        self.0.process_p::<P>(buf);
        self.1.process_p::<P>(buf);
        self.2.process_p::<P>(buf);
        self.3.process_p::<P>(buf);
    }

    #[inline(always)]
    fn reset(&mut self) {
        self.0.reset();
        self.1.reset();
        self.2.reset();
        self.3.reset();
    }
}

/// A memoryless [`Node`] (a gain, a waveshaper) applied to a stream: each vector of
/// consecutive samples goes through one `tick`.
///
/// Correct only for nodes whose output depends on the current input alone, so that
/// lanes holding different times are as independent as lanes holding different voices.
/// A node with state (a filter, a smoother) would mix up time, so use its stream form.
#[derive(Debug, Clone, Copy, Default)]
pub struct Memoryless<N>(pub N);

#[thermite::no_panic_all]
impl<W: GenericVector, N: Node<W>> StreamNode<W> for Memoryless<N> {
    #[inline(always)]
    fn process_p<P: Policy>(&mut self, buf: &mut [W::Element]) {
        memoryless_p::<W, N, P>(&mut self.0, buf);
    }

    #[inline(always)]
    fn reset(&mut self) {
        self.0.reset();
    }
}

#[thermite::dispatch(W, outline)]
fn memoryless_p<W: GenericVector, N: Node<W>, P: Policy>(node: &mut N, buf: &mut [W::Element]) {
    let l = W::LANES;
    assert!(buf.len().is_multiple_of(l), "length is not whole vectors");
    let mut n = 0;
    while n < buf.len() {
        // SAFETY: `n + l <= buf.len()`.
        unsafe {
            let p = buf.as_mut_ptr().add(n);
            node.tick_p::<P>(W::load(p)).store(p);
        }
        n += l;
    }
}
