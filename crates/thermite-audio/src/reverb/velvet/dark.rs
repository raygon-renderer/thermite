//! Dark velvet noise: rectangular pulses, a lowpass shaped by their widths
//! (Fagerstrom, Meyer-Kahlen, Schlecht and Valimaki, DAFx 2022, and the extended model of
//! Fagerstrom, Schlecht and Valimaki, JAES 2024).
//!
//! A pulse of width `w` at delay `k` is a box filter over `w` samples delayed by `k`.
//! Box-filter the input once per distinct width (the dictionary), and every pulse is a
//! single tap on its width's signal: [`SparseFir`] with one input per width.

use core::marker::PhantomData;

use thermite::math::policy::Policy;
use thermite::prelude::*;

use thermite_dsp::conv::{SparseFir, Tap};
use thermite_dsp::node::BlockSliceNode;

/// Velvet convolution with rectangular pulses: the input box-filtered over each of the
/// `W` widths, then a [`SparseFir`] from those `W` signals to `C` outputs (tap lists
/// `taps[c][j]` for width `j`, e.g. from [`super::dark_velvet`] via
/// [`split_by_width`]).
pub struct DarkVelvet<V, T, const W: usize, const C: usize> {
    widths: [u32; W],
    /// The tap lists, one input per pulse width.
    pub fir: SparseFir<V, T, W, C>,
    _v: PhantomData<V>,
}

impl<V: FloatVector, T: AsRef<[Tap<V::Element>]>, const W: usize, const C: usize> DarkVelvet<V, T, W, C> {
    /// Box filters of `widths` samples feeding `fir`, input `j` being width `j`.
    ///
    /// # Panics
    ///
    /// If a width is zero.
    #[inline(always)]
    pub fn new(widths: [u32; W], fir: SparseFir<V, T, W, C>) -> Self {
        assert!(widths.iter().all(|&w| w >= 1), "widths must be nonzero");
        Self {
            widths,
            fir,
            _v: PhantomData,
        }
    }

    #[inline(always)]
    fn max_width(&self) -> usize {
        self.widths.iter().copied().max().unwrap_or(1) as usize
    }

    /// Region lengths in buffer order: the FIR's buffer, input history, planar box
    /// sums, interleaved box frames.
    #[inline(always)]
    fn lens(&self) -> [usize; 4] {
        let b = self.fir.block();
        // Saturating: an absurd layout asks for a buffer no slice holds.
        let planar = W.saturating_mul(b);
        [self.fir.buffer_len(), (self.max_width() - 1).saturating_add(b), planar, planar]
    }
}

impl<V: FloatVector, T: AsRef<[Tap<V::Element>]>, const W: usize, const C: usize> BlockSliceNode<V>
    for DarkVelvet<V, T, W, C>
{
    #[inline(always)]
    fn inputs(&self) -> usize {
        1
    }

    #[inline(always)]
    fn outputs(&self) -> usize {
        C
    }

    #[inline(always)]
    fn block(&self) -> usize {
        self.fir.block()
    }

    #[inline(always)]
    fn buffer_len(&self) -> usize {
        let [a, b, c, d] = self.lens();
        a.saturating_add(b).saturating_add(c).saturating_add(d)
    }

    #[inline(always)]
    fn process_p<P: Policy>(&mut self, buf: &mut [V::Element], input: &[V::Element], output: &mut [V::Element]) {
        let (b, wmax, lens) = (self.fir.block(), self.max_width(), self.lens());
        assert_eq!(input.len(), b, "input must be one block");
        let (fir_buf, rest) = buf.split_at_mut(lens[0]);
        let (hist, rest) = rest.split_at_mut(lens[1]);
        let (planar, rest) = rest.split_at_mut(lens[2]);
        let frames = &mut rest[..lens[3]];

        // hist[i] is the input `wmax - 1 - i` samples before this block's first.
        hist[wmax - 1..].copy_from_slice(input);
        for j in 0..W {
            box_sum::<V>(hist, self.widths[j] as usize, wmax, &mut planar[j * b..][..b]);
        }
        hist.copy_within(b.., 0);
        for j in 0..W {
            for n in 0..b {
                frames[n * W + j] = planar[j * b + n];
            }
        }
        self.fir.process_p::<P>(fir_buf, frames, output);
    }

    #[inline(always)]
    fn reset(&mut self, buf: &mut [V::Element]) {
        let len = self.buffer_len();
        buf[..len].fill(V::Element::ZERO);
        let fir_len = self.fir.buffer_len();
        self.fir.reset(&mut buf[..fir_len]);
    }
}

/// `y[n] = sum_(i < w) hist[n + wmax - 1 - i]`: the input summed over the last `w`
/// samples.
#[thermite::dispatch(V)]
fn box_sum<V: FloatVector>(hist: &[V::Element], w: usize, wmax: usize, y: &mut [V::Element]) {
    let l = V::LANES;
    assert!(w >= 1 && w <= wmax && y.len().is_multiple_of(l), "malformed box layout");
    // Checked: with `u32` widths on a 32-bit target the sum can wrap and pass a short
    // history to the unchecked loads.
    assert!(
        matches!((wmax - 1).checked_add(y.len()), Some(n) if hist.len() >= n),
        "history too short"
    );
    for n in (0..y.len()).step_by(l) {
        let mut acc = V::ZERO;
        for i in 0..w {
            // SAFETY: `n + wmax - 1 - i + l <= wmax - 1 + y.len() <= hist.len()`.
            acc += unsafe { V::load_unaligned(hist.as_ptr().add(n + wmax - 1 - i)) };
        }
        acc.copy_to_slice(&mut y[n..][..l]);
    }
}

/// Sorts `(width index, tap)` pairs from [`super::dark_velvet`] into one tap list per
/// width.
#[cfg(feature = "alloc")]
pub fn split_by_width<E: Copy, const W: usize>(pairs: &[(usize, Tap<E>)]) -> [alloc::vec::Vec<Tap<E>>; W] {
    let mut lists: [alloc::vec::Vec<Tap<E>>; W] = core::array::from_fn(|_| alloc::vec::Vec::new());
    for &(j, tap) in pairs {
        lists[j].push(tap);
    }
    lists
}
