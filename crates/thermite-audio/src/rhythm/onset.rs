//! Spectral-flux onset strength with SuperFlux's vibrato suppression.

use alloc::vec;
use alloc::vec::Vec;

use thermite::LargeInt;
use thermite::math::RealMath;
use thermite::prelude::*;

use thermite_dsp::conv::FftBackend;

use super::{GROUPS, RhythmError, half, int, lane0, positive_finite};

/// Settings for [`SpectralFlux`].
#[derive(Clone, Copy, Debug)]
pub struct OnsetParams<E> {
    /// Input sample rate in Hz.
    pub sample_rate: E,
    /// Samples between analysis frames: the onset function's period.
    pub hop: usize,
    /// Resolution of the logarithmic filterbank.
    pub bands_per_octave: usize,
    /// Lowest band center in Hz.
    pub f_min: E,
    /// Highest band center in Hz (clamped below Nyquist).
    pub f_max: E,
    /// `$\gamma$` in the magnitude compression `$\ln(1 + \gamma X)$`, where a full-scale
    /// sinusoid has magnitude `$X = 1$`.
    pub compression: E,
    /// Frames between the two spectra the flux compares.
    pub lag: usize,
    /// Band-group edges in Hz: the flux is summed separately below the first, between
    /// the two, and above the second, so each group's periodicity can be judged alone.
    pub splits: [E; GROUPS - 1],
}

impl<E: FloatElement> OnsetParams<E> {
    /// Defaults for `sample_rate`: hop 512, 12 bands per octave from 30 Hz to 16 kHz,
    /// `$\gamma = 1000$`, lag 1.
    #[must_use]
    pub fn new(sample_rate: E) -> Self {
        Self {
            sample_rate,
            hop: 512,
            bands_per_octave: 12,
            f_min: int(30),
            f_max: int(16_000),
            compression: int(1000),
            lag: 1,
            splits: [int(250), int(2500)],
        }
    }
}

/// Onset strength per frame from a short-time spectrum (SuperFlux, Bock and Widmer,
/// "Maximum filter vibrato suppression for onset detection", DAFx 2013): a Hann-windowed
/// FFT every `hop` samples, a triangular filterbank on a logarithmic frequency axis,
/// log compression, then the half-wave rectified increase over the spectrum `lag`
/// frames earlier after a 3-band maximum filter on that earlier spectrum, so a partial
/// that glides into a neighboring band (vibrato) does not register as an onset:
///
/// ```math
/// \mathrm{SF}(n) = \sum_b \max\big(0,\; Y_n(b) - \max_{|i| \le 1} Y_{n-\mu}(b+i)\big),
/// \qquad Y_n(b) = \ln\big(1 + \gamma\, \textstyle\sum_k F_{bk} |X_n(k)|\big)
/// ```
///
/// summed per band group ([`GROUPS`] of them, split at `splits`). A tracker can then
/// weigh each group by how periodic its onsets are: the beat may sit in the kick drum
/// while the highs carry off-beat hats or unrelated noise, or the other way around.
///
/// Bands run in lanes. The window length is the FFT backend's length. Frame `n` (from
/// 0) ends at input sample `(n + 1) hop` and is stamped at the middle of its newest hop
/// (see [`Self::time`]). Input before the first sample is taken as silence.
pub struct SpectralFlux<V: FloatVector, F> {
    fft: F,
    hop: usize,
    lag: usize,
    compression: V::Element,
    /// Hann window scaled so a full-scale sinusoid on a bin has magnitude 1.
    window: Vec<V::Element>,
    /// The last window of input, oldest first.
    input: Vec<V::Element>,
    /// New samples since the last frame.
    fill: usize,
    /// Windowed frame, the transform's input.
    time: Vec<V::Element>,
    /// Spectrum, padded to whole vectors.
    re: Vec<V::Element>,
    im: Vec<V::Element>,
    mag: Vec<V::Element>,
    /// Filterbank: band `b` weights `weights[offset[b]..offset[b + 1]]` onto bins from
    /// `start[b]`.
    start: Vec<usize>,
    offset: Vec<usize>,
    weights: Vec<V::Element>,
    /// Band energies, padded.
    bands: Vec<V::Element>,
    /// Per-band flux, padded.
    flux: Vec<V::Element>,
    /// Band index ranges of the groups.
    groups: [usize; GROUPS + 1],
    /// The last `lag + 1` compressed spectra, each `stride` long with one zero guard
    /// before the bands and at least one after.
    history: Vec<V::Element>,
    stride: usize,
    frames: u64,
}

// RULE ZERO: per-frame control and construction. The methods below do scalar element
// work and pass `V` to the dispatched kernels (`hann`, `apply_window`,
// `band_energies`, `superflux`).
impl<V: RealMath, F: FftBackend<V::Element>> SpectralFlux<V, F> {
    /// An onset detector with `fft.len()` as its window length.
    ///
    /// # Panics
    ///
    /// If the hop is zero or longer than the window, `lag` is zero, or the filterbank
    /// gets no band between `f_min` and `f_max`.
    #[must_use]
    pub fn new(fft: F, params: &OnsetParams<V::Element>) -> Self {
        match Self::try_new(fft, params) {
            Ok(onset) => onset,
            Err(e) => panic!("{e}"),
        }
    }

    /// [`Self::new`], reporting invalid settings instead of panicking.
    ///
    /// # Errors
    ///
    /// If the sample rate is not positive and finite, the hop is zero or longer than the
    /// window, `lag` is zero, or the filterbank gets no band between `f_min` and `f_max`.
    pub fn try_new(fft: F, params: &OnsetParams<V::Element>) -> Result<Self, RhythmError> {
        type E<V> = <V as GenericVector>::Element;
        let n = fft.len();
        let l = V::LANES;
        if !positive_finite(params.sample_rate) {
            return Err(RhythmError::Rate);
        }
        if !(params.hop > 0 && params.hop <= n) {
            return Err(RhythmError::Hop);
        }
        if params.lag == 0 {
            return Err(RhythmError::Lag);
        }

        let window = hann::<V>(n);
        let bins = n / 2 + 1;
        // Spectra padded past the last band's vector-padded weights.
        let padded = bins.div_ceil(l) * l + l;
        let (start, offset, weights, centers) = filterbank::<V>(n, bins, params).ok_or(RhythmError::Bands)?;
        let nb = start.len();
        let stride = nb.div_ceil(l) * l + 2;
        // Group g holds the bands centered below splits[g] (and at or above the one
        // before).
        let df = params.sample_rate / int(n as LargeInt);
        let mut groups = [nb; GROUPS + 1];
        groups[0] = 0;
        for (g, &split) in params.splits.iter().enumerate() {
            groups[g + 1] = centers
                .iter()
                .position(|&c| int::<E<V>>(c as LargeInt) * df >= split)
                .unwrap_or(nb)
                .max(groups[g]);
        }

        Ok(Self {
            fft,
            hop: params.hop,
            lag: params.lag,
            compression: params.compression,
            window,
            input: vec![E::<V>::ZERO; n],
            fill: 0,
            time: vec![E::<V>::ZERO; n],
            re: vec![E::<V>::ZERO; padded],
            im: vec![E::<V>::ZERO; padded],
            mag: vec![E::<V>::ZERO; padded],
            start,
            offset,
            weights,
            bands: vec![E::<V>::ZERO; stride],
            flux: vec![E::<V>::ZERO; stride],
            groups,
            history: vec![E::<V>::ZERO; (params.lag + 1) * stride],
            stride,
            frames: 0,
        })
    }

    /// Window length in samples.
    #[inline(always)]
    pub fn window_len(&self) -> usize {
        self.window.len()
    }

    /// Samples between frames.
    #[inline(always)]
    pub fn hop(&self) -> usize {
        self.hop
    }

    /// Filterbank bands.
    #[inline(always)]
    pub fn bands(&self) -> usize {
        self.start.len()
    }

    /// Frames produced so far.
    #[inline(always)]
    pub fn frames(&self) -> u64 {
        self.frames
    }

    /// The input sample frame `n` is stamped at: the middle of its newest hop, `(n +
    /// 1/2) hop`. Log compression makes the flux jump as soon as an onset enters the
    /// window, at the window's newest end, so a sharp onset first raises the flux in the
    /// frame whose last hop holds it, anywhere in that hop.
    #[inline(always)]
    pub fn time(&self, n: u64) -> u64 {
        n * self.hop as u64 + self.hop as u64 / 2
    }

    /// Band index ranges of the groups: group `g` is bands `groups()[g]..groups()[g + 1]`
    /// (possibly empty).
    #[inline(always)]
    pub fn groups(&self) -> &[usize; GROUPS + 1] {
        &self.groups
    }

    /// Takes up to the next frame's worth of `input`, returning the samples consumed and,
    /// if a frame completed, its onset strength per band group.
    pub fn push(&mut self, input: &[V::Element]) -> (usize, Option<[V::Element; GROUPS]>) {
        let n = self.window.len();
        let take = input.len().min(self.hop - self.fill);
        let at = n - self.hop + self.fill;
        self.input[at..at + take].copy_from_slice(&input[..take]);
        self.fill += take;
        if self.fill < self.hop {
            return (take, None);
        }
        self.fill = 0;
        let odf = self.frame();
        self.input.copy_within(self.hop.., 0);
        (take, Some(odf))
    }

    /// Clears the input history and spectra, keeping the window and filterbank.
    pub fn reset(&mut self) {
        self.input.fill(V::Element::ZERO);
        self.history.fill(V::Element::ZERO);
        self.fill = 0;
        self.frames = 0;
    }

    /// The onset strength of the window in `input`, per group.
    fn frame(&mut self) -> [V::Element; GROUPS] {
        apply_window::<V>(&self.input, &self.window, &mut self.time);
        let bins = self.window.len() / 2 + 1;
        self.fft.forward(&self.time, &mut self.re[..bins], &mut self.im[..bins]);
        band_energies::<V>(
            &self.re,
            &self.im,
            &mut self.mag,
            &self.start,
            &self.offset,
            &self.weights,
            &mut self.bands,
        );

        let slots = self.lag as u64 + 1;
        let cur = (self.frames % slots) as usize * self.stride;
        let prev = ((self.frames + 1) % slots) as usize * self.stride;
        self.frames += 1;
        let (lo, hi) = self.history.split_at_mut(cur.max(prev));
        let (cur, prev) = if cur > prev {
            (&mut hi[..self.stride], &lo[prev..][..self.stride])
        } else {
            (&mut lo[cur..][..self.stride], &hi[..self.stride])
        };
        superflux::<V>(&self.bands, cur, prev, &mut self.flux, self.compression);
        let mut out = [V::Element::ZERO; GROUPS];
        for (g, o) in out.iter_mut().enumerate() {
            for &f in &self.flux[self.groups[g]..self.groups[g + 1]] {
                *o = *o + f;
            }
        }
        out
    }
}

/// Periodic Hann window of length `n`, scaled by `2 / sum(w) = 4 / n` so a full-scale
/// sinusoid on a bin has magnitude 1.
#[thermite::dispatch(V, outline)]
pub(crate) fn hann<V: RealMath>(n: usize) -> Vec<V::Element> {
    type E<V> = <V as GenericVector>::Element;
    let scale = int::<E<V>>(4) / int(n as LargeInt);
    let mut window = vec![E::<V>::ZERO; n];
    for (i, w) in window.iter_mut().enumerate() {
        let c = lane0((V::splat(int::<E<V>>(2 * i as LargeInt) / int(n as LargeInt))).cos_pi());
        *w = (E::<V>::ONE - c) * half::<E<V>>() * scale;
    }
    window
}

/// `x * window` into `out`.
#[thermite::dispatch(V, outline)]
pub(crate) fn apply_window<V: FloatVector>(x: &[V::Element], window: &[V::Element], out: &mut [V::Element]) {
    let l = V::LANES;
    let n = out.len();
    assert!(x.len() == n && window.len() == n, "window length mismatch");
    let mut i = 0;
    while i + l <= n {
        (V::from_slice(&x[i..]) * V::from_slice(&window[i..])).copy_to_slice(&mut out[i..]);
        i += l;
    }
    while i < n {
        out[i] = x[i] * window[i];
        i += 1;
    }
}

/// `mag = |re + i im|` up to the last bin the filterbank reads, then each band's
/// weighted sum of `mag`. Band weights are zero padded to whole vectors, and `mag` and
/// the spectra to whole vectors past the last band.
#[thermite::dispatch(V, outline)]
fn band_energies<V: FloatVector>(
    re: &[V::Element],
    im: &[V::Element],
    mag: &mut [V::Element],
    start: &[usize],
    offset: &[usize],
    weights: &[V::Element],
    bands: &mut [V::Element],
) {
    let l = V::LANES;
    let nb = start.len();
    let used = start[nb - 1] + (offset[nb] - offset[nb - 1]);
    assert!(
        used <= mag.len() && re.len() >= mag.len() && im.len() >= mag.len() && bands.len() >= nb,
        "malformed filterbank layout"
    );
    let mut i = 0;
    while i < used {
        let (a, b) = (V::from_slice(&re[i..]), V::from_slice(&im[i..]));
        a.mul_adde(a, b * b).sqrt().copy_to_slice(&mut mag[i..]);
        i += l;
    }
    for b in 0..nb {
        let (o, s, len) = (offset[b], start[b], offset[b + 1] - offset[b]);
        let mut acc = V::ZERO;
        let mut k = 0;
        while k < len {
            acc = V::from_slice(&weights[o + k..]).mul_adde(V::from_slice(&mag[s + k..]), acc);
            k += l;
        }
        bands[b] = acc.sum_elements();
    }
}

/// Compresses `bands` into `cur` (offset by the guard) and writes each band's flux
/// against the band-wise 3-maximum of `prev`.
#[thermite::dispatch(V, outline)]
fn superflux<V: RealMath>(
    bands: &[V::Element],
    cur: &mut [V::Element],
    prev: &[V::Element],
    flux: &mut [V::Element],
    gamma: V::Element,
) {
    let l = V::LANES;
    let g = V::splat(gamma);
    let mut i = 0;
    while i + l + 2 <= cur.len() {
        let y = (V::from_slice(&bands[i..]) * g).ln_1p();
        y.copy_to_slice(&mut cur[i + 1..]);
        let r = V::from_slice(&prev[i..]).max(V::from_slice(&prev[i + 1..])).max(V::from_slice(&prev[i + 2..]));
        (y - r).max(V::ZERO).copy_to_slice(&mut flux[i..]);
        i += l;
    }
}

/// Triangular filters between consecutive distinct bins nearest to log-spaced centers,
/// each normalized to unit sum and zero padded to whole vectors: `(start, offset,
/// weights)` as in [`SpectralFlux`], and
/// each band's center bin.
// RULE ZERO: runs once at construction. Its vector work is one one-lane `exp2` per
// band. Move into a dispatched helper if it grows.
fn filterbank<V: RealMath>(
    n: usize,
    bins: usize,
    p: &OnsetParams<V::Element>,
) -> Option<(Vec<usize>, Vec<usize>, Vec<V::Element>, Vec<usize>)> {
    type E<V> = <V as GenericVector>::Element;
    if !(p.f_min > E::<V>::ZERO && p.f_min < p.f_max) || p.bands_per_octave == 0 {
        return None;
    }
    let df = p.sample_rate / int(n as LargeInt);
    let nyquist = p.sample_rate * half::<E<V>>();
    let top = if p.f_max < nyquist { p.f_max } else { nyquist };

    // Nearest bin to each center, without repeats.
    let mut centers: Vec<usize> = Vec::new();
    let mut m = 0;
    let mut k = 0;
    loop {
        let f = p.f_min * lane0(V::splat(int::<E<V>>(m) / int(p.bands_per_octave as LargeInt)).exp2());
        if f > top {
            break;
        }
        // Round f / df: the smallest k with f < (k + 1/2) df.
        while k + 1 < bins && int::<E<V>>(2 * k as LargeInt + 1) * df * half::<E<V>>() <= f {
            k += 1;
        }
        if centers.last() != Some(&k) {
            centers.push(k);
        }
        m += 1;
    }
    if centers.len() < 3 {
        return None;
    }

    let (mut start, mut offset, mut weights) = (Vec::new(), vec![0], Vec::new());
    for t in centers.windows(3) {
        let (a, c, b) = (t[0], t[1], t[2]);
        start.push(a);
        let first = weights.len();
        let mut sum = E::<V>::ZERO;
        for j in a..=b {
            let w = if j <= c {
                int::<E<V>>((j - a) as LargeInt) / int((c - a) as LargeInt)
            } else {
                int::<E<V>>((b - j) as LargeInt) / int((b - c) as LargeInt)
            };
            sum = sum + w;
            weights.push(w);
        }
        for w in &mut weights[first..] {
            *w = *w / sum;
        }
        // Zero padding to whole vectors.
        while !(weights.len() - first).is_multiple_of(V::LANES) {
            weights.push(E::<V>::ZERO);
        }
        offset.push(weights.len());
    }
    let centers = centers[1..centers.len() - 1].to_vec();
    Some((start, offset, weights, centers))
}
