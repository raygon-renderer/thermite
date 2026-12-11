//! Short-time Fourier resynthesis, as in "Fourier analysis and reconstruction of audio
//! signals" (M. Puckette, "The Theory and Technique of Electronic Music").

use thermite::const_splat;
use thermite::math::TranscendentalMath;
use thermite::math::policy::Policy;
use thermite::prelude::*;

use crate::conv::FftBackend;
use crate::node::SliceNode;

/// Overlapping windows.
const WINDOWS: usize = 4;

/// One window's spectra for one lane, handed to a [`Spectral`] processor: the input
/// spectrum (read-only) and the output spectrum (cleared to 0 before the call).
pub struct SpectralWindow<'a, E> {
    /// The lane (channel) this spectrum belongs to.
    pub lane: usize,
    /// Window length in samples.
    pub length: usize,
    /// Samples processed when this window completed (its last sample).
    pub samples: u64,
    /// Input spectrum, real parts of `length / 2 + 1` bins (DC to Nyquist),
    /// unnormalized.
    pub input_re: &'a [E],
    /// Input spectrum, imaginary parts.
    pub input_im: &'a [E],
    /// Output spectrum, real parts: set it to the input for an identity.
    pub output_re: &'a mut [E],
    /// Output spectrum, imaginary parts.
    pub output_im: &'a mut [E],
}

impl<E: Copy> SpectralWindow<'_, E> {
    /// Number of bins, `length / 2 + 1`.
    #[inline(always)]
    pub fn bins(&self) -> usize {
        self.input_re.len()
    }

    /// Copies the input spectrum to the output.
    #[inline(always)]
    pub fn forward(&mut self) {
        self.output_re.copy_from_slice(self.input_re);
        self.output_im.copy_from_slice(self.input_im);
    }
}

/// A spectral processor for [`Resynth`]: called once per window per lane. Closures
/// `FnMut(&mut SpectralWindow<E>)` implement it.
pub trait Spectral<E> {
    /// Writes `window`'s output spectrum from its input spectrum.
    fn process(&mut self, window: &mut SpectralWindow<'_, E>);
}

impl<E, T: FnMut(&mut SpectralWindow<'_, E>)> Spectral<E> for T {
    #[inline(always)]
    fn process(&mut self, window: &mut SpectralWindow<'_, E>) {
        self(window)
    }
}

/// Frequency-domain resynthesis with four overlapping windows. Each lane is a channel.
/// Every `N / 4` samples the window that just filled is
/// transformed, handed to the processor per lane, inverse transformed and overlap-added
/// back. The Hann window `0.5 + 0.5 cos(2 pi (i - N/2) / N)` is applied before the
/// transform and again after, and the overlap of four squared windows (1.5) is
/// normalized by `z = 2/3` (fundsp's `Resynth` uses the same). Latency is `N` samples.
/// A processor that copies its input reconstructs the input exactly (to rounding) once the windows all
/// overlap, `2N` samples in.
///
/// One processor serves every lane (it sees [`SpectralWindow::lane`]). The FFT backend
/// must have length `N`. Memory lives in a caller's slice ([`buffer_len`](SliceNode::buffer_len)).
/// [`Owned`](crate::node::Owned) allocates it.
pub struct Resynth<V, F, S> {
    fft: F,
    /// The spectral processor, called per window per lane.
    pub processor: S,
    length: usize,
    /// Each window's position, 0...N.
    index: [usize; WINDOWS],
    samples: u64,
    z: V,
}

impl<V: TranscendentalMath, F: FftBackend<V::Element>, S: Spectral<V::Element>> Resynth<V, F, S> {
    /// A resynthesizer of window length `fft.len()` (a power of two, at least 4).
    ///
    /// # Panics
    ///
    /// If the length is not a power of two of at least 4.
    #[inline(always)]
    pub fn new(fft: F, processor: S) -> Self {
        let length = fft.len();
        assert!(
            length >= 4 && length.is_power_of_two(),
            "window length must be a power of two, at least 4"
        );
        let q = length / 4;
        Self {
            fft,
            processor,
            length,
            index: [0, q, 2 * q, 3 * q],
            samples: 0,
            z: const_splat!(ratio <V::Element>: 2 / 3),
        }
    }

    /// Window length `N`.
    #[inline(always)]
    pub fn length(&self) -> usize {
        self.length
    }

    /// Element offsets of the buffer regions: per window input and output rings
    /// (`N` rows of lanes each), the Hann window (`N`), the transform scratch (`N`
    /// samples, then four spectra of `N / 2 + 1`).
    #[inline(always)]
    fn layout(&self) -> (usize, usize, usize) {
        let ring = self.length * V::LANES;
        let hann = 2 * WINDOWS * ring;
        let scratch = hann + self.length;
        (ring, hann, scratch)
    }

    /// Writes the Hann window into the buffer (on the first sample after a reset).
    #[inline(always)]
    fn write_hann(&self, buf: &mut [V::Element]) {
        let (_, hann, _) = self.layout();
        let n = self.length;
        let inv = V::Element::ONE / V::Element::from_int(n as thermite::LargeInt);
        for i in 0..n {
            let x = V::splat(V::Element::from_int(2 * i as thermite::LargeInt - n as thermite::LargeInt) * inv);
            buf[hann + i] = (x.cos_pi() * V::HALF + V::HALF).extract::<0>();
        }
    }

    /// Transforms, processes and inverse transforms window `w` for every lane.
    // RULE ZERO: per-lane element gathers, FFT backend calls and the scalar processor,
    // no `V` arithmetic.
    fn transform(&mut self, buf: &mut [V::Element], w: usize) {
        let (ring, _, scratch) = self.layout();
        let (n, l) = (self.length, V::LANES);
        let bins = n / 2 + 1;
        let inv_n = V::Element::ONE / V::Element::from_int(n as thermite::LargeInt);
        let (rings, rest) = buf.split_at_mut(scratch);
        let (time, spectra) = rest.split_at_mut(n);
        let (in_re, spectra) = spectra.split_at_mut(bins);
        let (in_im, spectra) = spectra.split_at_mut(bins);
        let (out_re, spectra) = spectra.split_at_mut(bins);
        let out_im = &mut spectra[..bins];
        let (input, output) = rings.split_at_mut(WINDOWS * ring);
        let input = &input[w * ring..][..ring];
        let output = &mut output[w * ring..][..ring];
        for lane in 0..l {
            for i in 0..n {
                time[i] = input[i * l + lane];
            }
            self.fft.forward(time, in_re, in_im);
            out_re.fill(V::Element::ZERO);
            out_im.fill(V::Element::ZERO);
            let mut window = SpectralWindow {
                lane,
                length: n,
                samples: self.samples,
                input_re: in_re,
                input_im: in_im,
                output_re: out_re,
                output_im: out_im,
            };
            self.processor.process(&mut window);
            self.fft.inverse(out_re, out_im, time);
            for i in 0..n {
                output[i * l + lane] = time[i] * inv_n;
            }
        }
    }
}

impl<V: TranscendentalMath, F: FftBackend<V::Element>, S: Spectral<V::Element>> SliceNode<V>
    for Resynth<V, F, S>
{
    // The per-sample overlap-add has no recurrence, and the transforms come in bursts.
    const LATENCY: usize = 1;
    const FMA_OPS: usize = 16;

    #[inline(always)]
    fn buffer_len(&self) -> usize {
        let (_, _, scratch) = self.layout();
        scratch + self.length + 4 * (self.length / 2 + 1)
    }

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, buf: &mut [V::Element], x: V) -> V {
        assert!(
            buf.len() >= self.buffer_len(),
            "buffer shorter than the resynthesizer needs"
        );
        if self.samples == 0 {
            self.write_hann(buf);
        }
        let (ring, hann, _) = self.layout();
        let l = V::LANES;
        let mut out = V::ZERO;
        for w in 0..WINDOWS {
            let i = self.index[w];
            let wv = V::splat(buf[hann + i]);
            (x * wv).copy_to_slice(&mut buf[w * ring + i * l..][..l]);
            let y = V::from_slice(&buf[(WINDOWS + w) * ring + i * l..][..l]);
            out = y.mul_adde(wv * self.z, out);
            self.index[w] = (i + 1) & (self.length - 1);
        }
        self.samples += 1;
        if self.samples & (self.length as u64 / 4 - 1) == 0 {
            for w in 0..WINDOWS {
                if self.index[w] == 0 && self.samples >= self.length as u64 {
                    self.transform(buf, w);
                }
            }
        }
        out
    }

    #[inline(always)]
    fn reset(&mut self, buf: &mut [V::Element]) {
        // Rings and FFT scratch. The Hann window between them stays.
        let (_, hann, scratch) = self.layout();
        let len = SliceNode::<V>::buffer_len(self);
        buf[..hann].fill(V::Element::ZERO);
        buf[scratch..len].fill(V::Element::ZERO);
        let q = self.length / 4;
        self.index = [0, q, 2 * q, 3 * q];
        self.samples = 0;
    }
}
