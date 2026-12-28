//! Uniformly partitioned convolution from many inputs to many outputs.

use thermite::math::policy::Policy;
use thermite::prelude::*;

use super::FftBackend;
use super::segment::Segment;
use crate::node::BlockSliceNode;

/// Uniformly partitioned overlap-save convolution with `inputs` inputs and `outputs`
/// outputs (a filter matrix): output `c` is `sum_i x_i * h_{c,i}`. Block `B`, FFT size
/// `2B`, as [`Upols`](super::Upols).
///
/// Each block transforms every input once into its own frequency-domain delay line. Each
/// output then accumulates all inputs' delay lines against its responses in one pass
/// (bins in lanes, the accumulators in registers across inputs and partitions) and
/// inverse transforms once. Per block: `inputs` forward and `outputs` inverse
/// transforms. A binaural decoder is this with the ambisonic channels as inputs and the
/// two ears as outputs.
///
/// Frames are time-major: `[T][inputs]` in, `[T][outputs]` out. Spectra live in the
/// buffer and survive [`reset`](BlockSliceNode::reset). Load them with
/// [`set_ir`](Self::set_ir).
pub struct MimoUpols<V, F> {
    seg: Segment<V, F>,
    inputs: usize,
    outputs: usize,
}

impl<V: FloatVector, F: FftBackend<V::Element>> MimoUpols<V, F> {
    /// A convolver of block `block` for responses up to `ir_len` taps. `fft` must have
    /// length `2 * block`.
    ///
    /// # Panics
    ///
    /// If `block`, `inputs` or `outputs` is zero, or `fft.len() != 2 * block`.
    #[inline(always)]
    pub fn new(fft: F, block: usize, ir_len: usize, inputs: usize, outputs: usize) -> Self {
        assert!(block > 0, "block must be nonzero");
        let parts = ir_len.div_ceil(block).max(1);
        Self {
            seg: Segment::new(fft, block, parts, inputs, outputs),
            inputs,
            outputs,
        }
    }

    /// Partitions per response.
    #[inline(always)]
    #[thermite::no_panic]
    pub fn parts(&self) -> usize {
        self.seg.parts()
    }

    /// Input windows (`2B` samples each), then the segment.
    #[inline(always)]
    fn split<'a>(&self, buf: &'a mut [V::Element]) -> (&'a mut [V::Element], &'a mut [V::Element]) {
        buf.split_at_mut(self.inputs * 2 * self.seg.size())
    }

    /// Loads the response `ir` from input `input` to output `output` (at most `parts() *
    /// B` taps). Unloaded pairs stay zero.
    ///
    /// # Panics
    ///
    /// If `input` or `output` is out of range or `ir` is too long.
    #[inline(always)]
    pub fn set_ir(&mut self, buf: &mut [V::Element], output: usize, input: usize, ir: &[V::Element]) {
        assert!(
            output < self.outputs && input < self.inputs,
            "input or output out of range"
        );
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
            self.seg.load_staged(sbuf, output, input, p);
        }
    }
}

#[cfg(feature = "realfft")]
impl<V: FloatVector> MimoUpols<V, super::RealFft<V::Element>>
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
    pub fn with_real_fft(block: usize, ir_len: usize, inputs: usize, outputs: usize) -> Self {
        Self::new(super::RealFft::new(2 * block), block, ir_len, inputs, outputs)
    }
}

impl<V: FloatVector, F: FftBackend<V::Element>> super::FilterMatrix<V> for MimoUpols<V, F> {
    #[inline(always)]
    fn set_ir(&mut self, buf: &mut [V::Element], output: usize, input: usize, ir: &[V::Element]) {
        MimoUpols::set_ir(self, buf, output, input, ir);
    }
}

impl<V: FloatVector, F: FftBackend<V::Element>> BlockSliceNode<V> for MimoUpols<V, F> {
    #[inline(always)]
    fn inputs(&self) -> usize {
        self.inputs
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
        self.inputs * 2 * self.seg.size() + self.seg.buffer_len()
    }

    #[inline(always)]
    fn process_p<P: Policy>(&mut self, buf: &mut [V::Element], input: &[V::Element], output: &mut [V::Element]) {
        let (b, i_n, c_n) = (self.seg.size(), self.inputs, self.outputs);
        assert_eq!(input.len(), b * i_n, "input must be one block of frames");
        assert_eq!(output.len(), b * c_n, "output must be one block of frames");
        let (windows, sbuf) = self.split(buf);

        for i in 0..i_n {
            let window = &mut windows[i * 2 * b..][..2 * b];
            window.copy_within(b.., 0);
            for t in 0..b {
                window[b + t] = input[t * i_n + i];
            }
            self.seg.push(sbuf, i, window);
        }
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
        let (windows, sbuf) = self.split(buf);
        windows.fill(V::Element::ZERO);
        self.seg.reset(sbuf);
    }
}
