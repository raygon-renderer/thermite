//! One uniformly partitioned overlap-save stage: the core of [`Upols`](super::Upols) and
//! of each segment of [`Nupols`](super::Nupols).

use core::marker::PhantomData;

use thermite::prelude::*;

use super::mac_layout::MacLayout;
use super::{FftBackend, round_up};

/// Partitions of `size` taps held as spectra, a frequency-domain delay line of input
/// spectra per input, and the multiply-accumulate between them: each of `outputs`
/// outputs is the sum over `inputs` inputs of that input convolved with its response.
/// FFT size `2 size`.
///
/// Buffer regions in order: delay lines (`[input][part]`), response spectra
/// (`[output][input][part]`), the accumulated spectrum, and a `2 size` time region
/// (staging for transforms, then the inverse's output).
pub(crate) struct Segment<V, F> {
    fft: F,
    size: usize,
    parts: usize,
    inputs: usize,
    outputs: usize,
    /// Bins per spectrum, `size + 1` rounded up to whole vectors, the padding zero.
    bins: usize,
    /// Delay-line slot holding the newest input spectrum.
    slot: usize,
    _v: PhantomData<V>,
}

// Splits the caller's buffer, checked.
#[inline(always)]
fn split<E>(buf: &mut [E], lens: [usize; 4]) -> [&mut [E]; 4] {
    let (fdl, rest) = buf.split_at_mut(lens[0]);
    let (spectra, rest) = rest.split_at_mut(lens[1]);
    let (acc, rest) = rest.split_at_mut(lens[2]);
    [fdl, spectra, acc, &mut rest[..lens[3]]]
}

impl<V: FloatVector, F: FftBackend<V::Element>> Segment<V, F> {
    /// # Panics
    ///
    /// If `size`, `parts`, `inputs` or `outputs` is zero, or `fft.len() != 2 * size`.
    #[inline(always)]
    pub fn new(fft: F, size: usize, parts: usize, inputs: usize, outputs: usize) -> Self {
        assert!(
            size > 0 && parts > 0 && inputs > 0 && outputs > 0,
            "size, parts, inputs and outputs must be nonzero"
        );
        assert_eq!(fft.len(), 2 * size, "FFT length must be twice the partition size");
        let bins = round_up(size + 1, V::LANES);
        Self {
            fft,
            size,
            parts,
            inputs,
            outputs,
            bins,
            slot: 0,
            _v: PhantomData,
        }
    }

    #[inline(always)]
    #[thermite::no_panic]
    pub fn size(&self) -> usize {
        self.size
    }

    #[inline(always)]
    #[thermite::no_panic]
    pub fn parts(&self) -> usize {
        self.parts
    }

    #[inline(always)]
    #[thermite::no_panic]
    fn lens(&self) -> [usize; 4] {
        // Saturating: an absurd layout asks for a buffer no slice holds.
        let spectrum = self.bins.saturating_mul(2);
        let lines = self.parts.saturating_mul(spectrum).saturating_mul(self.inputs);
        [
            lines,
            lines.saturating_mul(self.outputs),
            spectrum,
            self.size.saturating_mul(2),
        ]
    }

    #[inline(always)]
    #[thermite::no_panic]
    pub fn buffer_len(&self) -> usize {
        let [a, b, c, d] = self.lens();
        a.saturating_add(b).saturating_add(c).saturating_add(d)
    }

    /// The `2 size` time region: stage a partition for [`load_staged`](Self::load_staged)
    /// or an input window for [`push_staged`](Self::push_staged).
    #[inline(always)]
    pub fn staging<'a>(&self, buf: &'a mut [V::Element]) -> &'a mut [V::Element] {
        let [.., time] = split(buf, self.lens());
        time
    }

    /// Transforms the partition staged in the time region (taps in the first `size`,
    /// zeros after) into spectrum `p` of the response from input `i` to output `c`,
    /// scaled by `1 / 2 size` so the unnormalized inverse comes out at unit gain.
    #[inline(always)]
    pub fn load_staged(&mut self, buf: &mut [V::Element], c: usize, i: usize, p: usize) {
        assert!(
            c < self.outputs && i < self.inputs && p < self.parts,
            "partition out of range"
        );
        let bins = self.bins;
        let [_, spectra, _, time] = split(buf, self.lens());
        let spectrum = &mut spectra[((c * self.inputs + i) * self.parts + p) * 2 * bins..][..2 * bins];
        let (re, im) = spectrum.split_at_mut(bins);
        self.fft.forward(time, re, im);
        let k = V::splat(<V::Element as FloatElement>::from_int(
            (2 * self.size) as thermite::LargeInt,
        ));
        scale::<V>(spectrum, V::ONE / k);
    }

    /// Spectrum region of input `i`'s newest delay-line slot.
    #[inline(always)]
    fn slot_range(&self, i: usize) -> core::ops::Range<usize> {
        assert!(i < self.inputs, "input out of range");
        let start = (i * self.parts + self.slot) * 2 * self.bins;
        start..start + 2 * self.bins
    }

    /// Transforms input `i`'s `2 size` samples `window` into its newest delay-line slot.
    #[inline(always)]
    pub fn push(&mut self, buf: &mut [V::Element], i: usize, window: &[V::Element]) {
        let (range, bins) = (self.slot_range(i), self.bins);
        let [fdl, ..] = split(buf, self.lens());
        let (xr, xi) = fdl[range].split_at_mut(bins);
        self.fft.forward(window, xr, xi);
    }

    /// [`push`](Self::push) of the window staged in the time region.
    #[inline(always)]
    pub fn push_staged(&mut self, buf: &mut [V::Element], i: usize) {
        let (range, bins) = (self.slot_range(i), self.bins);
        let [fdl, _, _, time] = split(buf, self.lens());
        let (xr, xi) = fdl[range].split_at_mut(bins);
        self.fft.forward(time, xr, xi);
    }

    /// Output `c`'s `size` new samples for the newest windows: every input's delay line
    /// times its partitions, summed and inverse transformed. Valid until the next call
    /// on this segment.
    #[inline(always)]
    pub fn output<'a>(&mut self, buf: &'a mut [V::Element], c: usize) -> &'a [V::Element] {
        assert!(c < self.outputs, "output out of range");
        let bins = self.bins;
        let [fdl, spectra, acc, time] = split(buf, self.lens());
        let per_output = self.inputs * self.parts * 2 * bins;
        mac::<V>(
            fdl,
            &spectra[c * per_output..][..per_output],
            acc,
            self.slot,
            self.parts,
            self.inputs,
            bins,
        );
        let (re, im) = acc.split_at(bins);
        self.fft.inverse(re, im, time);
        &time[self.size..]
    }

    /// Moves the delay line on after a window's outputs are taken.
    #[inline(always)]
    #[thermite::no_panic]
    pub fn advance(&mut self) {
        self.slot = if self.slot + 1 == self.parts { 0 } else { self.slot + 1 };
    }

    /// Clears the delay line and scratch, keeping the response spectra.
    #[inline(always)]
    pub fn reset(&mut self, buf: &mut [V::Element]) {
        let [fdl, _, acc, time] = split(buf, self.lens());
        fdl.fill(V::Element::ZERO);
        acc.fill(V::Element::ZERO);
        time.fill(V::Element::ZERO);
        self.slot = 0;
    }
}

/// `x *= s` over whole vectors.
#[thermite::dispatch(V, outline)]
#[thermite::no_panic]
fn scale<V: FloatVector>(x: &mut [V::Element], s: V) {
    for chunk in x.chunks_exact_mut(V::LANES) {
        (V::from_slice(chunk) * s).copy_to_slice(chunk);
    }
}

/// `acc = sum_i sum_p X_i[slot - p] H_i[p]` over every bin: `fdl` holds `inputs` delay
/// lines of `parts` spectra and `h` one output's `inputs x parts` spectra, each
/// `[re; bins][im; bins]`.
#[thermite::dispatch(V, outline)]
fn mac<V: FloatVector>(
    fdl: &[V::Element],
    h: &[V::Element],
    acc: &mut [V::Element],
    slot: usize,
    parts: usize,
    inputs: usize,
    bins: usize,
) {
    let l = V::LANES;
    // These bounds make every load in `mac_tile` in range, so it reads unchecked: a
    // bounds check per load would be a scheduling barrier in the partition loop. The
    // sizes are computed without wrapping: a wrapped one would pass a short region.
    let layout = MacLayout::new(parts, inputs, bins).expect("convolver layout overflows");
    assert!(bins.is_multiple_of(l) && slot < parts, "malformed convolver layout");
    assert!(
        fdl.len() >= layout.total() && h.len() >= layout.total() && acc.len() >= 2 * bins,
        "convolver regions too short"
    );
    let mut j = 0;
    while j + 2 * l <= bins {
        mac_tile::<V, 2>(fdl, h, acc, slot, &layout, j);
        j += 2 * l;
    }
    while j < bins {
        mac_tile::<V, 1>(fdl, h, acc, slot, &layout, j);
        j += l;
    }
}

/// [`mac`] for `K` bin vectors from bin `j`. The four real products of each complex
/// multiply accumulate separately, so each partition adds four independent FMA chains
/// per bin vector. The accumulators stay in registers across every input.
#[inline(always)]
#[thermite::no_panic]
fn mac_tile<V: FloatVector, const K: usize>(
    fdl: &[V::Element],
    h: &[V::Element],
    acc: &mut [V::Element],
    slot: usize,
    layout: &MacLayout,
    j: usize,
) {
    let l = V::LANES;
    let (parts, inputs, bins) = (layout.parts(), layout.inputs(), layout.bins());
    let mut rr = [V::ZERO; K];
    let mut ii = [V::ZERO; K];
    let mut ri = [V::ZERO; K];
    let mut ir = [V::ZERO; K];
    for i in 0..inputs {
        let mut s = slot;
        for p in 0..parts {
            // SAFETY: `mac` asserted `fdl` and `h` hold `layout.total()` elements, and
            // `i < inputs`, `s, p < parts`, `j + K l <= bins`: every load below is inside
            // the `K l` elements from `offset` or the `bins` after them (proved in
            // `mac_layout`).
            unsafe {
                let x = fdl.as_ptr().add(layout.offset(i, s, j, K * l));
                let hp = h.as_ptr().add(layout.offset(i, p, j, K * l));
                for k in 0..K {
                    let xr = V::load_unaligned(x.add(k * l));
                    let xi = V::load_unaligned(x.add(bins + k * l));
                    let hr = V::load_unaligned(hp.add(k * l));
                    let hi = V::load_unaligned(hp.add(bins + k * l));
                    rr[k] = xr.mul_adde(hr, rr[k]);
                    ii[k] = xi.mul_adde(hi, ii[k]);
                    ri[k] = xr.mul_adde(hi, ri[k]);
                    ir[k] = xi.mul_adde(hr, ir[k]);
                }
            }
            s = if s == 0 { parts - 1 } else { s - 1 };
        }
    }
    let (re, im) = acc.split_at_mut(bins.min(acc.len()));
    let mut re = re.get_mut(j..).unwrap_or_default().chunks_exact_mut(l);
    let mut im = im.get_mut(j..).unwrap_or_default().chunks_exact_mut(l);
    for k in 0..K {
        if let (Some(re), Some(im)) = (re.next(), im.next()) {
            (rr[k] - ii[k]).copy_to_slice(re);
            (ri[k] + ir[k]).copy_to_slice(im);
        }
    }
}
