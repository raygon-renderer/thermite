//! Uniformly partitioned overlap-save convolution.

use thermite::math::policy::Policy;
use thermite::prelude::*;

use super::FftBackend;
use super::segment::Segment;
use crate::node::BlockSliceNode;

/// Uniformly partitioned overlap-save convolution (UPOLS; F. Wefers, "Partitioned
/// convolution algorithms for real-time auralization", RWTH Aachen, 2014): one input,
/// `outputs` impulse responses, block `B`, FFT size `2B`.
///
/// Each response is cut into `P = ceil(len / B)` partitions of `B` taps, held as
/// spectra. Every block transforms the last `2B` input samples once into a frequency-
/// domain delay line of `P` spectra, multiplies and accumulates it against each
/// output's partitions bin by bin (lanes = bins), and inverse transforms. The last `B`
/// samples of each inverse are that output's block. Called with whole blocks it adds no
/// latency. Streamed through an adapter it lags one block, which a response's first `B`
/// zero taps (a predelay) can absorb: drop them before [`set_ir`](Self::set_ir).
///
/// Cost per sample grows with the response length. For long responses see
/// [`Nupols`](super::Nupols).
///
/// Spectra live in the buffer and survive [`reset`](BlockSliceNode::reset). Load each
/// output's response with [`set_ir`](Self::set_ir) or
/// [`set_ir_frames`](Self::set_ir_frames) before processing.
pub struct Upols<V, F> {
    seg: Segment<V, F>,
    outputs: usize,
}

impl<V: FloatVector, F: FftBackend<V::Element>> Upols<V, F> {
    /// A convolver of block `block` for responses up to `ir_len` taps, with `outputs`
    /// responses. `fft` must have length `2 * block`.
    ///
    /// # Panics
    ///
    /// If `block` or `outputs` is zero, or `fft.len() != 2 * block`.
    #[inline(always)]
    pub fn new(fft: F, block: usize, ir_len: usize, outputs: usize) -> Self {
        assert!(block > 0 && outputs > 0, "block and outputs must be nonzero");
        let parts = ir_len.div_ceil(block).max(1);
        Self {
            seg: Segment::new(fft, block, parts, 1, outputs),
            outputs,
        }
    }

    /// Partitions per response.
    #[inline(always)]
    #[thermite::no_panic]
    pub fn parts(&self) -> usize {
        self.seg.parts()
    }

    /// Input window of `2B` samples, then the segment.
    // Splits the caller's buffer, checked.
    #[inline(always)]
    fn split<'a>(&self, buf: &'a mut [V::Element]) -> (&'a mut [V::Element], &'a mut [V::Element]) {
        buf.split_at_mut(2 * self.seg.size())
    }

    /// Loads output `output`'s response `ir` (at most `parts() * B` taps).
    ///
    /// # Panics
    ///
    /// If `output` is out of range or `ir` is too long.
    #[inline(always)]
    pub fn set_ir(&mut self, buf: &mut [V::Element], output: usize, ir: &[V::Element]) {
        assert!(output < self.outputs, "output out of range");
        let b = self.seg.size();
        assert!(
            ir.len() <= self.parts() * b,
            "impulse response longer than the convolver"
        );
        let (_, sbuf) = self.split(buf);
        for p in 0..self.parts() {
            let time = self.seg.staging(sbuf);
            time.fill(V::Element::ZERO);
            let taps = &ir[(p * b).min(ir.len())..((p + 1) * b).min(ir.len())];
            time[..taps.len()].copy_from_slice(taps);
            self.seg.load_staged(sbuf, output, 0, p);
        }
    }

    /// Loads every output's response from time-major frames `[T][outputs]` (`T` at most
    /// `parts() * B`), the layout of multichannel impulse-response renders.
    ///
    /// # Panics
    ///
    /// If `frames` is not whole frames or is too long.
    #[inline(always)]
    pub fn set_ir_frames(&mut self, buf: &mut [V::Element], frames: &[V::Element]) {
        let c_n = self.outputs;
        let len = frames.len() / c_n;
        assert_eq!(frames.len(), len * c_n, "frames are not whole");
        let b = self.seg.size();
        assert!(len <= self.parts() * b, "impulse response longer than the convolver");
        let (_, sbuf) = self.split(buf);
        for c in 0..c_n {
            for p in 0..self.parts() {
                let time = self.seg.staging(sbuf);
                time.fill(V::Element::ZERO);
                let end = ((p + 1) * b).min(len);
                for t in (p * b).min(end)..end {
                    time[t - p * b] = frames[t * c_n + c];
                }
                self.seg.load_staged(sbuf, c, 0, p);
            }
        }
    }
}

#[cfg(feature = "realfft")]
impl<V: FloatVector> Upols<V, super::RealFft<V::Element>>
where
    V::Element: realfft::FftNum,
{
    /// [`new`](Self::new) with its transform planned here: a
    /// [`RealFft`](super::RealFft) of length `2 * block`.
    ///
    /// # Panics
    ///
    /// As [`new`](Self::new).
    // RULE ZERO: construction only; forwards to `new`.
    pub fn with_real_fft(block: usize, ir_len: usize, outputs: usize) -> Self {
        Self::new(super::RealFft::new(2 * block), block, ir_len, outputs)
    }
}

impl<V: FloatVector, F: FftBackend<V::Element>> BlockSliceNode<V> for Upols<V, F> {
    #[inline(always)]
    fn inputs(&self) -> usize {
        1
    }

    #[inline(always)]
    fn outputs(&self) -> usize {
        self.outputs
    }

    #[inline(always)]
    fn block(&self) -> usize {
        self.seg.size()
    }

    #[inline(always)]
    fn buffer_len(&self) -> usize {
        2 * self.seg.size() + self.seg.buffer_len()
    }

    #[inline(always)]
    fn process_p<P: Policy>(&mut self, buf: &mut [V::Element], input: &[V::Element], output: &mut [V::Element]) {
        let (b, c_n) = (self.seg.size(), self.outputs);
        assert_eq!(input.len(), b, "input must be one block");
        assert_eq!(output.len(), b * c_n, "output must be one block of frames");
        let (window, sbuf) = self.split(buf);

        window.copy_within(b.., 0);
        window[b..].copy_from_slice(input);
        self.seg.push(sbuf, 0, window);
        for c in 0..c_n {
            let valid = self.seg.output(sbuf, c);
            for t in 0..b {
                output[t * c_n + c] = valid[t];
            }
        }
        self.seg.advance();
    }

    #[inline(always)]
    fn reset(&mut self, buf: &mut [V::Element]) {
        let (window, sbuf) = self.split(buf);
        window.fill(V::Element::ZERO);
        self.seg.reset(sbuf);
    }
}
