//! Causal Fourier tempogram on a logarithmic tempo axis.

use alloc::vec;
use alloc::vec::Vec;

use thermite::LargeInt;
use thermite::math::RealMath;
use thermite::prelude::*;

use super::{RhythmError, half, int, lane0, positive_finite};

/// Settings for [`Tempogram`].
#[derive(Clone, Copy, Debug)]
pub struct TempoParams<E> {
    /// Lowest tempo in beats per minute.
    pub bpm_min: E,
    /// Highest tempo in beats per minute.
    pub bpm_max: E,
    /// Tempo resolution.
    pub bins_per_octave: usize,
    /// Length `K` of the full (two-sided) analysis window in seconds. The causal
    /// tempogram uses its past half.
    pub window: E,
}

impl<E: FloatElement> TempoParams<E> {
    /// 60 to 240 BPM at 48 bins per octave, 6 s window.
    #[must_use]
    pub fn new() -> Self {
        Self {
            bpm_min: int(60),
            bpm_max: int(240),
            bins_per_octave: 48,
            window: int(6),
        }
    }
}

impl<E: FloatElement> Default for TempoParams<E> {
    fn default() -> Self {
        Self::new()
    }
}

/// The real-time Fourier tempogram of Meier, Chiu and Muller ("A Real-Time Beat
/// Tracking System with Zero Latency and Enhanced Controllability", TISMIR 7(1), 2024,
/// eq. 8), of `C` onset functions at once: at each new frame `$n_0$`, the windowed DFT
/// of the last `$N + 1$` frames at each tempo `$f_j$` (cycles per frame),
///
/// ```math
/// C_j = \sum_{k=0}^{N} w_k \,(\Delta_{n_0-k} - \bar\Delta)\, e^{2\pi i f_j k},
/// \qquad w_k = \frac{1 + \cos(\pi k / N)}{2 \sum_k w_k},
/// ```
///
/// the past half of a Hann window centered on the newest frame. `$\bar\Delta = \sum_k w_k
/// \Delta_{n_0-k}$` is the window-weighted mean, removed so the onset function's constant
/// part does not leak into the slow tempi.
///
/// A periodic onset function `$\cos(2\pi (f t - \varphi))$` (with `$t$` in frames
/// relative to `$n_0$`) gives `$C \approx \tfrac12 e^{-2\pi i \varphi}$`: the argument
/// is the pulse phase at `$n_0$`, and it turns by `$2\pi f$` per frame for the pulse's own
/// `$f$` whichever tempo it is measured at, which [`BeatTracker`](super::BeatTracker)
/// uses to place the tempo far more finely than the bins resolve it.
///
/// Tempo bins run in lanes, `bins_per_octave` per octave from `bpm_min`, evaluated by
/// Goertzel's recurrence (magnitudes only). [`Self::coefficients_at`] gives the complex
/// value at any tempo.
pub struct Tempogram<V: FloatVector, const C: usize = 1> {
    fps: V::Element,
    bpm_min: V::Element,
    bins_per_octave: usize,
    bins: usize,
    /// `N + 1`, and the per-channel stride (padded to whole vectors and an even count).
    len: usize,
    stride: usize,
    /// Onset functions, `[c][k]`, newest first, zero padded.
    history: Vec<V::Element>,
    weights: Vec<V::Element>,
    /// `w_k (Delta - mean)`, `[c][k]`, zero padded.
    centered: Vec<V::Element>,
    /// Per bin `$2\cos 2\pi f_j$`, padded with zero frequency to whole vectors.
    twice_cos: Vec<V::Element>,
    /// The last frame's `$|C_j|$`, `[c][j]`.
    mag: Vec<V::Element>,
    spread: [V::Element; C],
}

// RULE ZERO: per-frame control and construction. The methods below do scalar element
// work (plus one-lane `cos_pi` / `log2` / `exp2` at construction) and pass `V` to the
// dispatched kernels (`center`, `magnitudes`, `coefficients_at`).
impl<V: RealMath, const C: usize> Tempogram<V, C> {
    /// A tempogram of `C` onset functions at `fps` frames per second.
    ///
    /// # Panics
    ///
    /// If the tempo range is empty, the window is shorter than two frames, or
    /// `bpm_max` reaches the onset function's Nyquist rate.
    #[must_use]
    pub fn new(fps: V::Element, params: &TempoParams<V::Element>) -> Self {
        match Self::try_new(fps, params) {
            Ok(tempogram) => tempogram,
            Err(e) => panic!("{e}"),
        }
    }

    /// [`Self::new`], reporting invalid settings instead of panicking.
    ///
    /// # Errors
    ///
    /// If `fps` is not positive and finite, the tempo range is empty, `bins_per_octave` is
    /// 0, the window is shorter than two frames, or `bpm_max` reaches the onset function's
    /// Nyquist rate.
    pub fn try_new(fps: V::Element, params: &TempoParams<V::Element>) -> Result<Self, RhythmError> {
        type E<V> = <V as GenericVector>::Element;
        let l = V::LANES;
        const { assert!(C > 0, "a tempogram needs at least one onset function") };
        if !positive_finite(fps) {
            return Err(RhythmError::Rate);
        }
        if !(params.bpm_min > E::<V>::ZERO && params.bpm_min < params.bpm_max) || params.bins_per_octave == 0 {
            return Err(RhythmError::TempoRange);
        }
        if !(params.bpm_max < fps * int(30)) {
            return Err(RhythmError::TempoTooFast);
        }

        // N = half the window in frames, rounded down.
        let half_frames = params.window * fps * half::<E<V>>();
        if !positive_finite(half_frames) {
            return Err(RhythmError::TempoWindow);
        }
        let mut n = 1usize;
        while int::<E<V>>((n + 1) as LargeInt) <= half_frames {
            n += 1;
        }
        if n < 2 {
            return Err(RhythmError::TempoWindow);
        }
        let len = n + 1;
        let unit = if l > 1 { l } else { 2 };
        let stride = len.div_ceil(unit) * unit;

        let mut weights = vec![E::<V>::ZERO; stride];
        let mut sum = E::<V>::ZERO;
        for (k, w) in weights.iter_mut().enumerate().take(len) {
            let c = lane0(V::splat(int::<E<V>>(k as LargeInt) / int(n as LargeInt)).cos_pi());
            *w = (E::<V>::ONE + c) * half::<E<V>>();
            sum = sum + *w;
        }
        for w in &mut weights {
            *w = *w / sum;
        }

        // Bins: bpm_min * 2^(j / bpo) <= bpm_max.
        let bpo = params.bins_per_octave;
        let octaves = lane0(V::splat(params.bpm_max / params.bpm_min).log2());
        let mut bins = 1usize;
        while int::<E<V>>(bins as LargeInt) <= octaves * int(bpo as LargeInt) {
            bins += 1;
        }
        // Padding bins sit at zero frequency.
        let padded = bins.div_ceil(l) * l;
        let mut twice_cos = vec![int::<E<V>>(2); padded];
        for (j, t) in twice_cos.iter_mut().enumerate().take(bins) {
            let f = bin_bpm::<V>(params.bpm_min, bpo, int(j as LargeInt)) / (fps * int(60));
            *t = lane0(V::splat(f + f).cos_pi()) * int(2);
        }

        Ok(Self {
            fps,
            bpm_min: params.bpm_min,
            bins_per_octave: bpo,
            bins,
            len,
            stride,
            history: vec![E::<V>::ZERO; C * stride],
            weights,
            centered: vec![E::<V>::ZERO; C * stride],
            twice_cos,
            mag: vec![E::<V>::ZERO; C * padded],
            spread: [E::<V>::ZERO; C],
        })
    }

    /// Onset frames per second.
    #[inline(always)]
    pub fn fps(&self) -> V::Element {
        self.fps
    }

    /// `N`: frames in the past half window, excluding the newest.
    #[inline(always)]
    pub fn half_window(&self) -> usize {
        self.len - 1
    }

    /// The window `$w_k$`, newest frame first (normalized to unit sum, zero padded).
    #[inline(always)]
    pub fn weights(&self) -> &[V::Element] {
        &self.weights
    }

    /// Number of tempo bins.
    #[inline(always)]
    pub fn bins(&self) -> usize {
        self.bins
    }

    /// Tempo bins per octave.
    #[inline(always)]
    pub fn bins_per_octave(&self) -> usize {
        self.bins_per_octave
    }

    /// Tempo in BPM at fractional bin `j`.
    #[inline(always)]
    pub fn bpm(&self, j: V::Element) -> V::Element {
        bin_bpm::<V>(self.bpm_min, self.bins_per_octave, j)
    }

    /// `$|C_j|$` of onset function `c` for the last frame, one per bin (then padding).
    #[inline(always)]
    pub fn magnitudes(&self, c: usize) -> &[V::Element] {
        let padded = self.mag.len() / C;
        &self.mag[c * padded..][..padded]
    }

    /// Onset function `c`'s window-weighted mean absolute deviation `$\sum_k w_k
    /// |\Delta_{n_0-k} - \bar\Delta|$`, an upper bound on every `$|C|$`: their ratio
    /// measures how periodic the onset function is.
    #[inline(always)]
    pub fn spread(&self, c: usize) -> V::Element {
        self.spread[c]
    }

    /// Clears the onset history.
    pub fn reset(&mut self) {
        self.history.fill(V::Element::ZERO);
        self.centered.fill(V::Element::ZERO);
        self.mag.fill(V::Element::ZERO);
        self.spread = [V::Element::ZERO; C];
    }

    /// Appends one frame of each onset function and recomputes every bin.
    pub fn push(&mut self, x: [V::Element; C]) {
        let (len, stride) = (self.len, self.stride);
        for (c, &xc) in x.iter().enumerate() {
            let h = &mut self.history[c * stride..][..len];
            h.copy_within(..len - 1, 1);
            h[0] = xc;
        }
        self.spread = center::<V, C>(&self.history, &self.weights, stride, &mut self.centered);
        magnitudes::<V, C>(&self.centered, stride, &self.twice_cos, &mut self.mag);
    }

    /// Each onset function's `$C$` at an arbitrary tempo `bpm` (not just a bin center),
    /// as `(re, im)`.
    pub fn coefficients_at(&self, bpm: V::Element) -> [(V::Element, V::Element); C] {
        coefficients_at::<V, C>(&self.centered, self.stride, bpm / (self.fps * int(60)))
    }
}

/// Tempo of fractional bin `j`: `$\mathrm{bpm_{min}} \, 2^{j / \mathrm{bpo}}$`.
#[inline(always)]
fn bin_bpm<V: RealMath>(bpm_min: V::Element, bpo: usize, j: V::Element) -> V::Element {
    bpm_min * lane0(V::splat(j / int(bpo as LargeInt)).exp2())
}

/// Per channel: `centered = w (h - sum_k w_k h_k)`, returning `sum_k |centered_k|`.
/// Padding stays zero (its weights are zero).
#[thermite::dispatch(V, outline)]
fn center<V: FloatVector, const C: usize>(
    history: &[V::Element],
    weights: &[V::Element],
    stride: usize,
    centered: &mut [V::Element],
) -> [V::Element; C] {
    let l = V::LANES;
    assert!(
        weights.len() == stride && history.len() == C * stride && centered.len() == C * stride,
        "malformed tempogram layout"
    );
    let mut spread = [V::Element::ZERO; C];
    for c in 0..C {
        let h = &history[c * stride..][..stride];
        let out = &mut centered[c * stride..][..stride];
        let mut mean = V::ZERO;
        let mut k = 0;
        while k < stride {
            mean = V::from_slice(&weights[k..]).mul_adde(V::from_slice(&h[k..]), mean);
            k += l;
        }
        let mean = V::splat(mean.sum_elements());
        let mut abs = V::ZERO;
        let mut k = 0;
        while k < stride {
            let a = V::from_slice(&weights[k..]) * (V::from_slice(&h[k..]) - mean);
            a.copy_to_slice(&mut out[k..]);
            abs += a.abs();
            k += l;
        }
        spread[c] = abs.sum_elements();
    }
    spread
}

/// `|C_cj|` for every channel and bin by Goertzel's recurrence, oldest lag first:
///
/// ```math
/// s_m = a_m + 2\cos\omega_j\, s_{m-1} - s_{m-2}, \qquad
/// |C_j|^2 = s_1^2 + s_2^2 - 2\cos\omega_j\, s_1 s_2,
/// ```
///
/// with `$s_1, s_2$` the last two states (`$C_j = s_1 - e^{-i\omega_j} s_2$`). Two
/// operations per lag, bin and channel, and the subtraction is off the critical path
/// (`$a_m - s_{m-2}$` is ready a step early), so each channel's chain is one FMA per
/// lag and the channels' chains overlap. Two lags per step, so the states trade places
/// without copies. `a` is zero padded at the old end to an even `stride`, which leaves
/// the states at zero.
#[thermite::dispatch(V, outline)]
fn magnitudes<V: FloatVector, const C: usize>(
    a: &[V::Element],
    stride: usize,
    twice_cos: &[V::Element],
    mag: &mut [V::Element],
) {
    let l = V::LANES;
    let padded = twice_cos.len();
    assert!(
        a.len() == C * stride && stride.is_multiple_of(2) && padded.is_multiple_of(l) && mag.len() == C * padded,
        "malformed tempogram layout"
    );
    // Two bin vectors per pass cover the chain's latency when their 4 C states fit the
    // register file (with AVX2's 16, up to C = 3).
    let mut j = 0;
    if const { C <= 3 } {
        while j + 2 * l <= padded {
            goertzel::<V, C, 2>(a, stride, twice_cos, mag, padded, j);
            j += 2 * l;
        }
    }
    while j < padded {
        goertzel::<V, C, 1>(a, stride, twice_cos, mag, padded, j);
        j += l;
    }
}

/// [`magnitudes`] for the `W` bin vectors from `j`.
#[inline(always)]
fn goertzel<V: FloatVector, const C: usize, const W: usize>(
    a: &[V::Element],
    stride: usize,
    twice_cos: &[V::Element],
    mag: &mut [V::Element],
    padded: usize,
    j: usize,
) {
    let l = V::LANES;
    debug_assert!(j + W * l <= padded);
    let mut cc = [V::ZERO; W];
    for w in 0..W {
        // SAFETY: j + W l <= padded = twice_cos.len().
        cc[w] = unsafe { V::load(twice_cos.as_ptr().add(j + w * l)) };
    }
    let a = a.as_ptr();
    let mut s1 = [[V::ZERO; W]; C];
    let mut s2 = [[V::ZERO; W]; C];
    let mut k = stride;
    while k > 0 {
        k -= 2;
        for c in 0..C {
            // SAFETY: c * stride + k + 1 < C * stride.
            let (x1, x0) = unsafe {
                let p = a.add(c * stride + k);
                (V::splat(*p.add(1)), V::splat(*p))
            };
            for w in 0..W {
                let older = cc[w].mul_adde(s1[c][w], x1 - s2[c][w]);
                s2[c][w] = older;
                s1[c][w] = cc[w].mul_adde(older, x0 - s1[c][w]);
            }
        }
    }
    for c in 0..C {
        for w in 0..W {
            let (p, q) = (s1[c][w], s2[c][w]);
            // p^2 + q (q - 2 cos(w) p). Rounding can dip a near-zero result below 0.
            let m2 = p.mul_adde(p, q * cc[w].nmul_adde(p, q));
            // SAFETY: c * padded + j + W l <= C * padded.
            unsafe { m2.max(V::ZERO).sqrt().store(mag.as_mut_ptr().add(c * padded + j + w * l)) };
        }
    }
}

/// `sum_k a_ck e^{2 pi i f k}` per channel, lags in lanes: the lane rotations come from
/// one `sincos_pi`, then each vector of lags steps by `e^{2 pi i f LANES}`.
#[thermite::dispatch(V, outline)]
fn coefficients_at<V: RealMath, const C: usize>(
    a: &[V::Element],
    stride: usize,
    f: V::Element,
) -> [(V::Element, V::Element); C] {
    let l = V::LANES;
    assert!(a.len() == C * stride && stride.is_multiple_of(l), "malformed tempogram layout");
    let two_f = V::splat(f + f);
    let (mut zi, mut zr) = (V::indexed() * two_f).sincos_pi();
    let (si, sr) = (two_f * V::splat(V::Element::from_int(l as LargeInt))).sincos_pi();
    let mut acc_re = [V::ZERO; C];
    let mut acc_im = [V::ZERO; C];
    let a = a.as_ptr();
    let mut k = 0;
    while k < stride {
        for c in 0..C {
            // SAFETY: c * stride + k + l <= C * stride.
            let x = unsafe { V::load(a.add(c * stride + k)) };
            acc_re[c] = x.mul_adde(zr, acc_re[c]);
            acc_im[c] = x.mul_adde(zi, acc_im[c]);
        }
        let t = zr.mul_adde(sr, -(zi * si));
        zi = zr.mul_adde(si, zi * sr);
        zr = t;
        k += l;
    }
    let mut out = [(V::Element::ZERO, V::Element::ZERO); C];
    for c in 0..C {
        out[c] = (acc_re[c].sum_elements(), acc_im[c].sum_elements());
    }
    out
}
