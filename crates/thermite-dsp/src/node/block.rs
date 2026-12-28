//! Block processors: nodes that consume a whole block of frames per call.
//!
//! Some processors cannot run a sample at a time: an FFT convolver transforms a block,
//! and a time-in-lanes kernel fills a vector with consecutive samples. They work on
//! time-major frames (`[T][inputs]` in, `[T][outputs]` out, the bus layout) and keep
//! their memory in a caller's slice, like [`SliceNode`](super::SliceNode).
//! [`BorrowedBlock`] and [`OwnedBlock`] attach that memory and accept any number of
//! frames per call.

use thermite::math::policy::Policy;

use crate::policy::DefaultDspPolicy;
use thermite::prelude::*;

/// A processor that consumes exactly [`block`](Self::block) frames per call, with its
/// memory in a caller's buffer.
///
/// Called with whole blocks it adds no latency of its own: output frame `t` of a call
/// answers input frame `t` of the same call. Coefficients (filter taps, impulse
/// response spectra) may live in the buffer too, so [`reset`](Self::reset) clears only
/// signal state.
pub trait BlockSliceNode<V: GenericVector> {
    /// Input channels per frame.
    fn inputs(&self) -> usize;

    /// Output channels per frame.
    fn outputs(&self) -> usize;

    /// Frames per call.
    fn block(&self) -> usize;

    /// Length of the buffer this node needs, in elements.
    fn buffer_len(&self) -> usize;

    /// One block: `input` is `block() * inputs()` elements and `output` is `block() *
    /// outputs()`, both time-major. `buf` is at least [`buffer_len`](Self::buffer_len)
    /// elements, the same buffer every call. Math functions run under policy `P`.
    fn process_p<P: Policy>(&mut self, buf: &mut [V::Element], input: &[V::Element], output: &mut [V::Element]);

    /// [`process_p`](Self::process_p) under [`DefaultDspPolicy`].
    #[inline(always)]
    fn process(&mut self, buf: &mut [V::Element], input: &[V::Element], output: &mut [V::Element]) {
        self.process_p::<DefaultDspPolicy>(buf, input, output);
    }

    /// Clears the signal state in `buf` and in the node, keeping coefficients.
    fn reset(&mut self, buf: &mut [V::Element]);
}

/// Elements of buffer [`BorrowedBlock`] needs for `node`: the node's own buffer, then
/// one block of input and one of output staging.
#[inline(always)]
#[thermite::no_panic]
pub fn stream_len<V: GenericVector, A: BlockSliceNode<V>>(node: &A) -> usize {
    node.buffer_len() + node.block() * (node.inputs() + node.outputs())
}

/// Runs `node` over any number of frames through the staging blocks after its buffer.
/// Output lags input by exactly one block, however the frames are split across calls.
#[inline(always)]
fn stream<V: GenericVector, A: BlockSliceNode<V>, P: Policy>(
    node: &mut A,
    buf: &mut [V::Element],
    fill: &mut usize,
    input: &[V::Element],
    output: &mut [V::Element],
) {
    let (ni, no, b) = (node.inputs(), node.outputs(), node.block());
    assert!(no > 0, "a block node needs at least one output");
    let frames = output.len() / no;
    assert_eq!(output.len(), frames * no, "output is not whole frames");
    assert_eq!(input.len(), frames * ni, "input and output frame counts differ");

    let (nbuf, rest) = buf.split_at_mut(node.buffer_len());
    let (in_stage, rest) = rest.split_at_mut(b * ni);
    let out_stage = &mut rest[..b * no];

    let mut t = 0;
    while t < frames {
        let n = (b - *fill).min(frames - t);
        in_stage[*fill * ni..(*fill + n) * ni].copy_from_slice(&input[t * ni..(t + n) * ni]);
        output[t * no..(t + n) * no].copy_from_slice(&out_stage[*fill * no..(*fill + n) * no]);
        *fill += n;
        t += n;
        if *fill == b {
            node.process_p::<P>(nbuf, in_stage, out_stage);
            *fill = 0;
        }
    }
}

/// A [`BlockSliceNode`] streaming in a caller's buffer of at least [`stream_len`]
/// elements. Any number of frames per call, and output lags input by one block
/// ([`latency`](Self::latency)). For no added latency, feed whole blocks to the node
/// directly through [`parts`](Self::parts).
pub struct BorrowedBlock<'a, V: GenericVector, A> {
    /// The wrapped node. Its buffer is reachable through [`parts`](Self::parts).
    pub node: A,
    buf: &'a mut [V::Element],
    fill: usize,
}

// Not marked `no_panic_all`: every method but `latency` runs the wrapped node's own
// block code or slices by a length that node reports.
impl<'a, V: GenericVector, A: BlockSliceNode<V>> BorrowedBlock<'a, V, A> {
    /// Streams `node` in `buf`, as the buffer was left. Load coefficients through
    /// [`parts`](Self::parts) before the first call.
    ///
    /// # Panics
    ///
    /// If `buf` is shorter than [`stream_len`]`(&node)`.
    #[inline(always)]
    pub fn new(node: A, buf: &'a mut [V::Element]) -> Self {
        assert!(
            buf.len() >= stream_len::<V, A>(&node),
            "buffer shorter than the node needs"
        );
        Self { node, buf, fill: 0 }
    }

    /// Frames of delay between input and output.
    #[inline(always)]
    pub fn latency(&self) -> usize {
        self.node.block()
    }

    /// The node and its own buffer, for loading coefficients or direct block calls.
    #[inline(always)]
    pub fn parts(&mut self) -> (&mut A, &mut [V::Element]) {
        let len = self.node.buffer_len();
        (&mut self.node, &mut self.buf[..len])
    }

    /// Streams `input` (`[T][inputs]`) to `output` (`[T][outputs]`) under policy `P`.
    ///
    /// # Panics
    ///
    /// If the slices are not the same whole number of frames.
    #[inline(always)]
    pub fn process_p<P: Policy>(&mut self, input: &[V::Element], output: &mut [V::Element]) {
        stream::<V, A, P>(&mut self.node, self.buf, &mut self.fill, input, output);
    }

    /// [`process_p`](Self::process_p) under [`DefaultDspPolicy`].
    #[inline(always)]
    pub fn process(&mut self, input: &[V::Element], output: &mut [V::Element]) {
        self.process_p::<DefaultDspPolicy>(input, output);
    }

    /// Clears the node's signal state and the staging blocks.
    #[inline(always)]
    pub fn reset(&mut self) {
        let len = self.node.buffer_len();
        let (nbuf, rest) = self.buf.split_at_mut(len);
        self.node.reset(nbuf);
        rest.fill(V::Element::ZERO);
        self.fill = 0;
    }
}

/// A [`BlockSliceNode`] streaming in an allocated buffer, see [`BorrowedBlock`].
#[cfg(feature = "alloc")]
pub struct OwnedBlock<V: GenericVector, A> {
    /// The wrapped node. Its buffer is reachable through [`parts`](Self::parts).
    pub node: A,
    buf: alloc::vec::Vec<V::Element>,
    fill: usize,
}

#[cfg(feature = "alloc")]
// Not marked, as for `BorrowedBlock`.
impl<V: GenericVector, A: BlockSliceNode<V>> OwnedBlock<V, A> {
    /// Allocates a zeroed buffer of [`stream_len`]`(&node)` elements. Load coefficients
    /// through [`parts`](Self::parts) before the first call.
    #[inline(always)]
    pub fn new(node: A) -> Self {
        let buf = alloc::vec![V::Element::ZERO; stream_len::<V, A>(&node)];
        Self { node, buf, fill: 0 }
    }

    /// Frames of delay between input and output.
    #[inline(always)]
    pub fn latency(&self) -> usize {
        self.node.block()
    }

    /// The node and its own buffer, for loading coefficients or direct block calls.
    #[inline(always)]
    pub fn parts(&mut self) -> (&mut A, &mut [V::Element]) {
        let len = self.node.buffer_len();
        (&mut self.node, &mut self.buf[..len])
    }

    /// Streams `input` (`[T][inputs]`) to `output` (`[T][outputs]`) under policy `P`.
    ///
    /// # Panics
    ///
    /// If the slices are not the same whole number of frames.
    #[inline(always)]
    pub fn process_p<P: Policy>(&mut self, input: &[V::Element], output: &mut [V::Element]) {
        stream::<V, A, P>(&mut self.node, &mut self.buf, &mut self.fill, input, output);
    }

    /// [`process_p`](Self::process_p) under [`DefaultDspPolicy`].
    #[inline(always)]
    pub fn process(&mut self, input: &[V::Element], output: &mut [V::Element]) {
        self.process_p::<DefaultDspPolicy>(input, output);
    }

    /// Clears the node's signal state and the staging blocks.
    #[inline(always)]
    pub fn reset(&mut self) {
        let len = self.node.buffer_len();
        let (nbuf, rest) = self.buf.split_at_mut(len);
        self.node.reset(nbuf);
        rest.fill(V::Element::ZERO);
        self.fill = 0;
    }
}
