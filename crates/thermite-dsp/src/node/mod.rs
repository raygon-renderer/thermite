//! Per-lane audio nodes and the block driver that runs them.
//!
//! A [`Node`] has one stream in and one stream out per lane, where each lane is an
//! independent voice or channel. Sources (noise, oscillators at a fixed frequency)
//! ignore their input. A tuple runs its nodes in series (like fundsp's `>>` pipe), so
//! `(Noise, Pinkpass)` is fundsp's `pink()`.
//!
//! [`process_block`] runs a bank of nodes over a time-major `[T][G]` block (one sample
//! of every voice contiguous, the layout a mixing matrix reads) and keeps several voice
//! vectors' state ([`Node::TILE`]) in registers across the block, so their per-sample
//! dependency chains overlap.

use thermite::math::TranscendentalMathWithPolicy;
use thermite::math::policy::Policy;

use crate::math::db_amp;
use crate::policy::DefaultDspPolicy;
use thermite::prelude::*;

mod block;
mod settle;
mod stream;

pub use block::*;
pub use settle::*;
pub use stream::*;

/// One node per lane, advanced a sample at a time.
///
/// `LATENCY` and `FMA_OPS` describe one sample's cost so [`process_block`] can pick how
/// many nodes to run side by side ([`TILE`](Self::TILE)). A chain (tuple) has the
/// longest latency of its parts and the sum of their work.
///
/// Nodes implement [`tick_p`](Self::tick_p), generic over the math [`Policy`] any
/// transcendental in the kernel uses. [`tick`](Self::tick) is the default policy.
///
/// Nodes with large memory (delay lines) are [`SliceNode`]s, made into `Node`s by
/// [`Borrowed`] (a caller's slice) or [`Owned`] (an allocated buffer).
pub trait Node<V> {
    /// Cycles of the loop-carried dependency chain per sample (approximate, Zen 3).
    const LATENCY: usize;

    /// Multiplies and FMAs per sample: the work that shares the two FMA pipes.
    const FMA_OPS: usize;

    /// How many nodes [`process_block`] runs side by side (4, 2 or 1).
    ///
    /// Enough independent chains to keep the FMA pipes busy for one chain's latency,
    /// and no more: wider tiles only spill state to the stack.
    const TILE: usize = tile_width(Self::LATENCY, Self::FMA_OPS);

    /// Consumes one input sample per lane and returns one output sample per lane, with
    /// math functions evaluated under policy `P`.
    fn tick_p<P: Policy>(&mut self, x: V) -> V;

    /// Returns the node to its just-constructed running state: delay and filter
    /// states, envelope stages, phases, counters and random streams go back to where
    /// construction left them, while every parameter and coefficient keeps its current
    /// value (including ones changed after construction).
    fn reset(&mut self);

    /// [`tick_p`](Self::tick_p) under [`DefaultDspPolicy`].
    #[inline(always)]
    fn tick(&mut self, x: V) -> V {
        self.tick_p::<DefaultDspPolicy>(x)
    }
}

/// Chains needed to cover `latency` cycles when each costs `fma_ops / 2` cycles of
/// pipe time, rounded to a tile [`process_block`] has.
const fn tile_width(latency: usize, fma_ops: usize) -> usize {
    match (2 * latency).div_ceil(fma_ops) {
        0 | 1 => 1,
        2 => 2,
        _ => 4,
    }
}

const fn max(a: usize, b: usize) -> usize {
    if a > b { a } else { b }
}

impl<V, A: Node<V>, B: Node<V>> Node<V> for (A, B) {
    const LATENCY: usize = max(A::LATENCY, B::LATENCY);
    const FMA_OPS: usize = A::FMA_OPS + B::FMA_OPS;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        self.1.tick_p::<P>(self.0.tick_p::<P>(x))
    }

    #[inline(always)]
    fn reset(&mut self) {
        self.0.reset();
        self.1.reset();
    }
}

impl<V, A: Node<V>, B: Node<V>, C: Node<V>> Node<V> for (A, B, C) {
    const LATENCY: usize = max(max(A::LATENCY, B::LATENCY), C::LATENCY);
    const FMA_OPS: usize = A::FMA_OPS + B::FMA_OPS + C::FMA_OPS;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        self.2.tick_p::<P>(self.1.tick_p::<P>(self.0.tick_p::<P>(x)))
    }

    #[inline(always)]
    fn reset(&mut self) {
        self.0.reset();
        self.1.reset();
        self.2.reset();
    }
}

impl<V, A: Node<V>, B: Node<V>, C: Node<V>, D: Node<V>> Node<V> for (A, B, C, D) {
    const LATENCY: usize = max(max(A::LATENCY, B::LATENCY), max(C::LATENCY, D::LATENCY));
    const FMA_OPS: usize = A::FMA_OPS + B::FMA_OPS + C::FMA_OPS + D::FMA_OPS;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        self.3
            .tick_p::<P>(self.2.tick_p::<P>(self.1.tick_p::<P>(self.0.tick_p::<P>(x))))
    }

    #[inline(always)]
    fn reset(&mut self) {
        self.0.reset();
        self.1.reset();
        self.2.reset();
        self.3.reset();
    }
}

/// A constant gain after a node.
#[derive(Debug, Clone, Copy)]
pub struct Gain<V>(pub V);

#[thermite::no_panic_all]
impl<V: FloatVector> Gain<V> {
    /// Amplitude gain `gain` on every lane.
    #[inline(always)]
    pub fn splat(gain: V::Element) -> Self {
        Self(V::splat(gain))
    }
}

#[thermite::no_panic_all]
impl<V: TranscendentalMathWithPolicy> Gain<V> {
    /// Gain of `db` decibels on every lane: amplitude `10^(db / 20)` ([`db_amp`]).
    #[inline(always)]
    pub fn from_db(db: V::Element) -> Self {
        Self(db_amp(V::splat(db)))
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> Node<V> for Gain<V> {
    const LATENCY: usize = 0;
    const FMA_OPS: usize = 1;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        x * self.0
    }

    #[inline(always)]
    fn reset(&mut self) {}
}

/// Runs a bank of nodes over a time-major block in place: `buf` is `[T][G]` with `G =
/// nodes.len() * V::LANES`, and `nodes[j]` handles voices `j * LANES..(j + 1) * LANES`.
/// Sources ignore what `buf` held and overwrite it.
///
/// [`Node::TILE`] nodes at a time run the whole block, so their per-sample dependency
/// chains overlap.
///
/// # Panics
///
/// If `buf` is not a whole number of `G`-sample rows.
#[inline(always)]
pub fn process_block<V: FloatVector, N: Node<V>>(nodes: &mut [N], buf: &mut [V::Element]) {
    process_block_p::<V, N, DefaultDspPolicy>(nodes, buf);
}

/// The impulse response of `node` from its current state: `out[0]` is the output for a
/// unit input, the rest for zero input. Every lane gets the impulse. Reset the node first
/// for the response from rest.
#[inline(always)]
pub fn impulse_response<V: FloatVector, N: Node<V>>(node: &mut N, out: &mut [V]) {
    impulse_response_p::<V, N, DefaultDspPolicy>(node, out);
}

/// [`impulse_response`] with math functions evaluated under policy `P`.
#[thermite::dispatch(V, outline)]
pub fn impulse_response_p<V: FloatVector, N: Node<V>, P: Policy>(node: &mut N, out: &mut [V]) {
    let mut x = V::ONE;
    for y in out.iter_mut() {
        *y = node.tick_p::<P>(x);
        x = V::ZERO;
    }
}

/// The step response of `node` from its current state: the outputs for a unit input held
/// for `out.len()` samples, on every lane. Reset the node first for the response from rest.
#[inline(always)]
pub fn step_response<V: FloatVector, N: Node<V>>(node: &mut N, out: &mut [V]) {
    step_response_p::<V, N, DefaultDspPolicy>(node, out);
}

/// [`step_response`] with math functions evaluated under policy `P`.
#[thermite::dispatch(V, outline)]
pub fn step_response_p<V: FloatVector, N: Node<V>, P: Policy>(node: &mut N, out: &mut [V]) {
    for y in out.iter_mut() {
        *y = node.tick_p::<P>(V::ONE);
    }
}

/// [`process_block`] with math functions evaluated under policy `P`.
#[thermite::dispatch(V, outline)]
pub fn process_block_p<V: FloatVector, N: Node<V>, P: Policy>(nodes: &mut [N], buf: &mut [V::Element]) {
    let g = nodes.len() * V::LANES;
    if g == 0 {
        return;
    }
    assert_eq!(buf.len() % g, 0, "buf is not whole rows of G voices");

    let n = nodes.len();
    let mut j = 0;
    if N::TILE >= 4 {
        while j + 4 <= n {
            tile::<V, N, P, 4>(&mut nodes[j..j + 4], buf, g, j * V::LANES);
            j += 4;
        }
    }
    if N::TILE >= 2 {
        while j + 2 <= n {
            tile::<V, N, P, 2>(&mut nodes[j..j + 2], buf, g, j * V::LANES);
            j += 2;
        }
    }
    while j < n {
        tile::<V, N, P, 1>(&mut nodes[j..j + 1], buf, g, j * V::LANES);
        j += 1;
    }
}

/// `K` nodes over every row of `buf`, voices `base..base + K * LANES`. The nodes are
/// updated in place. `nodes` and `buf` are distinct `&mut` borrows, so their state
/// can live in registers across the rows.
#[inline(always)]
fn tile<V: FloatVector, N: Node<V>, P: Policy, const K: usize>(
    nodes: &mut [N],
    buf: &mut [V::Element],
    g: usize,
    base: usize,
) {
    let l = V::LANES;
    let nodes: &mut [N; K] = nodes.try_into().expect("tile of K nodes");

    for row in buf.chunks_exact_mut(g) {
        let row = &mut row[base..][..K * l];
        for k in 0..K {
            let x = V::from_slice(&row[k * l..][..l]);
            nodes[k].tick_p::<P>(x).copy_to_slice(&mut row[k * l..][..l]);
        }
    }
}

/// A node whose memory lives in a caller-provided buffer of elements, so it can run
/// without an allocator. [`Borrowed`] and [`Owned`] attach the buffer and make it a
/// [`Node`].
pub trait SliceNode<V: GenericVector> {
    /// See [`Node::LATENCY`].
    const LATENCY: usize;
    /// See [`Node::FMA_OPS`].
    const FMA_OPS: usize;

    /// Length of the buffer this node needs, in elements.
    fn buffer_len(&self) -> usize;

    /// One sample, with the node's memory in `buf` (at least
    /// [`buffer_len`](Self::buffer_len) elements, the same buffer every call).
    fn tick_p<P: Policy>(&mut self, buf: &mut [V::Element], x: V) -> V;

    /// [`tick_p`](Self::tick_p) with no bounds checks on `buf`, for a caller that owns
    /// the buffer and knows its size: nothing in it can panic. The default is the
    /// checked `tick_p`; nodes that index `buf` override it.
    ///
    /// # Safety
    ///
    /// `buf` holds at least [`buffer_len`](Self::buffer_len) elements.
    #[inline(always)]
    unsafe fn tick_unchecked_p<P: Policy>(&mut self, buf: &mut [V::Element], x: V) -> V {
        self.tick_p::<P>(buf, x)
    }

    /// Clears the signal state in `buf` and in the node (delay lines, histories,
    /// positions), keeping coefficients, including any stored in `buf` (such as
    /// [`LaneFir`](crate::filter::LaneFir) taps).
    fn reset(&mut self, buf: &mut [V::Element]);
}

/// A [`SliceNode`] running in a caller's buffer.
pub struct Borrowed<'a, V: GenericVector, A> {
    /// The wrapped node, free to retune between ticks.
    pub node: A,
    buf: &'a mut [V::Element],
}

#[thermite::no_panic_all]
impl<'a, V: GenericVector, A: SliceNode<V>> Borrowed<'a, V, A> {
    /// Runs `node` in `buf`, as the buffer was left. Call [`reset`](Self::reset) to start
    /// from silence.
    ///
    /// # Panics
    ///
    /// If `buf` is shorter than `node.buffer_len()`.
    #[inline(always)]
    #[may_panic]
    pub fn new(node: A, buf: &'a mut [V::Element]) -> Self {
        assert!(buf.len() >= node.buffer_len(), "buffer shorter than the node needs");
        Self { node, buf }
    }

    /// The node and its buffer, for node methods that take the buffer.
    #[inline(always)]
    pub fn parts(&mut self) -> (&mut A, &mut [V::Element]) {
        (&mut self.node, self.buf)
    }

    /// Clears the signal state, keeping coefficients ([`SliceNode::reset`]).
    #[inline(always)]
    #[may_panic]
    pub fn reset(&mut self) {
        self.node.reset(self.buf);
    }

    /// One sample through [`SliceNode::tick_unchecked_p`]: no bounds checks, so nothing
    /// in it can panic.
    ///
    /// # Safety
    ///
    /// The buffer still holds at least `self.node.buffer_len()` elements. [`new`](Self::new)
    /// checked that for the node it was given; `node` is public, so a node swapped in or
    /// retuned to need more since then breaks it.
    #[inline(always)]
    pub unsafe fn tick_unchecked_p<P: Policy>(&mut self, x: V) -> V {
        // SAFETY: per this function's contract.
        unsafe { self.node.tick_unchecked_p::<P>(self.buf, x) }
    }
}

#[thermite::no_panic_all]
impl<V: GenericVector, A: SliceNode<V>> Node<V> for Borrowed<'_, V, A> {
    const LATENCY: usize = A::LATENCY;
    const FMA_OPS: usize = A::FMA_OPS;

    // Runs the node's checked tick. `tick_unchecked_p` is the form with no panic.
    #[inline(always)]
    #[may_panic]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        self.node.tick_p::<P>(self.buf, x)
    }

    #[inline(always)]
    #[may_panic]
    fn reset(&mut self) {
        SliceNode::reset(&mut self.node, self.buf);
    }
}

/// A [`SliceNode`] with its buffer allocated, zeroed, alongside it.
#[cfg(feature = "alloc")]
pub struct Owned<V: GenericVector, A> {
    /// The wrapped node, free to retune between ticks.
    pub node: A,
    buf: alloc::vec::Vec<V::Element>,
}

#[cfg(feature = "alloc")]
#[thermite::no_panic_all]
impl<V: GenericVector, A: SliceNode<V>> Owned<V, A> {
    /// Allocates a zeroed buffer of `node.buffer_len()` elements for `node`.
    #[inline(always)]
    #[may_panic]
    pub fn new(node: A) -> Self {
        let buf = alloc::vec![V::Element::ZERO; node.buffer_len()];
        Self { node, buf }
    }

    /// The node and its buffer, for node methods that take the buffer.
    #[inline(always)]
    pub fn parts(&mut self) -> (&mut A, &mut [V::Element]) {
        (&mut self.node, &mut self.buf)
    }

    /// Clears the signal state, keeping coefficients ([`SliceNode::reset`]).
    #[inline(always)]
    #[may_panic]
    pub fn reset(&mut self) {
        self.node.reset(&mut self.buf);
    }

    /// One sample through [`SliceNode::tick_unchecked_p`]: no bounds checks, so nothing
    /// in it can panic.
    ///
    /// # Safety
    ///
    /// The buffer still holds at least `self.node.buffer_len()` elements. [`new`](Self::new)
    /// sized it for the node it was given; `node` is public, so a node swapped in or
    /// retuned to need more since then breaks it.
    #[inline(always)]
    pub unsafe fn tick_unchecked_p<P: Policy>(&mut self, x: V) -> V {
        // SAFETY: per this function's contract.
        unsafe { self.node.tick_unchecked_p::<P>(&mut self.buf, x) }
    }
}

#[cfg(feature = "alloc")]
#[thermite::no_panic_all]
impl<V: GenericVector, A: SliceNode<V>> Node<V> for Owned<V, A> {
    const LATENCY: usize = A::LATENCY;
    const FMA_OPS: usize = A::FMA_OPS;

    // Runs the node's checked tick. `tick_unchecked_p` is the form with no panic.
    #[inline(always)]
    #[may_panic]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        self.node.tick_p::<P>(&mut self.buf, x)
    }

    #[inline(always)]
    #[may_panic]
    fn reset(&mut self) {
        SliceNode::reset(&mut self.node, &mut self.buf);
    }
}
