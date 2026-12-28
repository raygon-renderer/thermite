//! Bar-level evidence for tempo candidates: onset self-similarity at 1, 2 and 4 beats.

use alloc::vec;
use alloc::vec::Vec;

use thermite::LargeInt;
use thermite::math::RealMath;
use thermite::prelude::*;

use super::clock::whole_part;
use super::{RhythmError, half, int};

/// Beat multiples whose lag the support averages.
const BEATS: [usize; 3] = [1, 2, 4];

/// Onset self-similarity at whole numbers of beats, for telling a tempo whose beats
/// group into bars from a stronger syncopated pulse at another rate (a 3-3-2 kick
/// pattern repeats every 3 sixteenths, but the whole pattern only every bar).
///
/// Keeps the last `window` seconds of the summed onset function at half the frame rate
/// (frame pairs summed) and, at each pair, its unbiased autocorrelation normalized by
/// lag 0:
///
/// ```math
/// r(\ell) = \frac{L}{L - \ell} \frac{\sum_n y_n y_{n+\ell}}{\sum_n y_n^2},
/// ```
///
/// with `$y$` the onset function minus its mean over the window. A tempo's support is
/// the mean of `$\max(0, r)$` at 1, 2 and 4 of its beats (each the peak within 1.5%
/// of the lag, a tempo bin's width). The autocorrelation sees the
/// repetition of the whole bar pattern, where a Fourier comb only sees its harmonics.
/// Lags run in lanes.
pub struct Meter<V: FloatVector> {
    /// Frames of history kept.
    len: usize,
    /// Summed onsets, newest first, zero padded to whole vectors. `mask` is 1 on the
    /// history and 0 on the padding.
    history: Vec<V::Element>,
    mask: Vec<V::Element>,
    /// The centered history, padded with zeros for whole-vector loads past its end.
    centered: Vec<V::Element>,
    /// `len / (len - lag)`.
    unbias: Vec<V::Element>,
    /// `r` for lags `0..lags`.
    acf: Vec<V::Element>,
    /// Per tempo bin and beat multiple, the lag range (inclusive) whose peak counts.
    lags: Vec<[(usize, usize); BEATS.len()]>,
    /// Per-bin support before octave folding.
    raw: Vec<V::Element>,
    bins_per_octave: usize,
    pending: Option<V::Element>,
}

// RULE ZERO: per-frame control and construction. The methods below do scalar element
// work and pass `V` to the dispatched kernels (`autocorrelation`, `power`).
impl<V: RealMath> Meter<V> {
    /// Bar-level support for the tempo of each bin in `bpm` (beats per minute, rising,
    /// `bins_per_octave` per octave), over the last `window` seconds of an onset
    /// function at `fps` frames per second.
    ///
    /// # Panics
    ///
    /// If four beats of the slowest tempo do not fit well inside the window.
    #[must_use]
    pub fn new(fps: V::Element, window: V::Element, bpm: &[V::Element], bins_per_octave: usize) -> Self {
        match Self::try_new(fps, window, bpm, bins_per_octave) {
            Ok(meter) => meter,
            Err(e) => panic!("{e}"),
        }
    }

    /// [`Self::new`], reporting invalid settings instead of panicking.
    ///
    /// # Errors
    ///
    /// If `bpm` is empty or holds a tempo that is not positive, or four beats of the
    /// slowest tempo do not fit well inside the window.
    pub fn try_new(
        fps: V::Element,
        window: V::Element,
        bpm: &[V::Element],
        bins_per_octave: usize,
    ) -> Result<Self, RhythmError> {
        type E<V> = <V as GenericVector>::Element;
        let rate = fps * half::<E<V>>();
        let len = whole_part(window * rate);
        let Some(&first) = bpm.first() else {
            return Err(RhythmError::TempoRange);
        };
        let slowest = bpm.iter().fold(first, |a, &b| if b < a { b } else { a });
        if !(slowest > E::<V>::ZERO) {
            return Err(RhythmError::TempoRange);
        }
        let longest = int::<E<V>>(4 * 60) / slowest * rate;
        let lags = whole_part(longest) + 2;
        if 2 * lags > len {
            return Err(RhythmError::MetricalWindow);
        }

        // Each lag reads the peak of r within 1.5% (about a tempo bin) and one sample
        // either side: the autocorrelation's peaks are narrow next to the bin spacing
        // and the onsets' jitter.
        let tol = const { <E<V> as FloatElement>::ConstRatio::<3, 200>::VALUE };
        let mut table = Vec::with_capacity(bpm.len());
        for &b in bpm {
            let mut row = [(0, 0); BEATS.len()];
            for (r, &m) in row.iter_mut().zip(&BEATS) {
                let lag = int::<E<V>>(60 * m as LargeInt) / b * rate;
                let lo = whole_part(lag - lag * tol).saturating_sub(1).max(1);
                let hi = (whole_part(lag + lag * tol) + 1).min(lags - 1);
                *r = (lo, hi);
            }
            table.push(row);
        }
        let l = V::LANES;
        let span = len.div_ceil(l) * l;
        let padded_lags = lags.div_ceil(l) * l;
        let mut mask = vec![E::<V>::ZERO; span];
        mask[..len].fill(E::<V>::ONE);
        // Unbiased normalization, `len / (len - l)`, 0 for the padding, which may reach
        // past `len`.
        let mut unbias = vec![E::<V>::ZERO; padded_lags];
        for (lag, u) in unbias.iter_mut().enumerate().take(lags) {
            *u = int::<E<V>>(len as LargeInt) / int((len - lag) as LargeInt);
        }
        Ok(Self {
            len,
            history: vec![E::<V>::ZERO; span],
            mask,
            centered: vec![E::<V>::ZERO; span + padded_lags.div_ceil(8) * 8 + l],
            unbias,
            acf: vec![E::<V>::ZERO; padded_lags],
            lags: table,
            raw: vec![E::<V>::ZERO; bpm.len()],
            bins_per_octave,
            pending: None,
        })
    }

    /// Clears the history.
    pub fn reset(&mut self) {
        self.history.fill(V::Element::ZERO);
        self.acf.fill(V::Element::ZERO);
        self.pending = None;
    }

    /// The normalized autocorrelation `r` by lag (at half the frame rate).
    #[inline(always)]
    pub fn autocorrelation(&self) -> &[V::Element] {
        &self.acf
    }

    /// The last [`factors`](Self::factors)'s per-bin support before octave
    /// folding.
    #[inline(always)]
    pub fn support(&self) -> &[V::Element] {
        &self.raw
    }

    /// Appends one onset frame. Every second one completes a pair and updates `r`,
    /// returning `true`.
    pub fn push(&mut self, x: V::Element) -> bool {
        let Some(p) = self.pending.take() else {
            self.pending = Some(x);
            return false;
        };
        let n = self.len;
        self.history.copy_within(..n - 1, 1);
        self.history[0] = p + x;
        autocorrelation::<V>(&self.history, &self.mask, &mut self.centered, &self.unbias, &mut self.acf);
        true
    }

    /// Writes each tempo bin's score factor `$\max(s, 1/20)^p$` to `out`, from its
    /// support `$s$` in `0..=1` and the exponent `$p$` (0 is neutral, and out-of-range
    /// padding gets the floor's power).
    ///
    /// Half a tempo always repeats wherever the tempo does, so the support is made
    /// octave-blind: each bin takes the best of itself and the bins an octave either
    /// side. A factor then only separates tempi in other ratios (3:2, 4:3, 5:4): it
    /// scales an octave pair alike, leaving their ratio, and so the octave choice, to
    /// the rest of the score.
    pub fn factors(&mut self, exponent: V::Element, out: &mut [V::Element]) {
        let r = &self.acf;
        for (s, lags) in self.raw.iter_mut().zip(&self.lags) {
            let mut sum = V::Element::ZERO;
            for &(lo, hi) in lags {
                let mut v = V::Element::ZERO;
                for &x in &r[lo..=hi] {
                    if x > v {
                        v = x;
                    }
                }
                sum = sum + v;
            }
            *s = sum / int(BEATS.len() as LargeInt);
        }
        let (bins, bpo) = (self.raw.len(), self.bins_per_octave);
        out.fill(V::Element::ZERO);
        for (j, o) in out.iter_mut().enumerate().take(bins) {
            let mut s = self.raw[j];
            if j >= bpo && self.raw[j - bpo] > s {
                s = self.raw[j - bpo];
            }
            if j + bpo < bins && self.raw[j + bpo] > s {
                s = self.raw[j + bpo];
            }
            *o = s;
        }
        power::<V>(exponent, out);
    }
}

/// `x = max(x, 1/20)^p` in place.
#[thermite::dispatch(V, outline)]
fn power<V: RealMath>(p: V::Element, x: &mut [V::Element]) {
    let l = V::LANES;
    let floor = thermite::const_splat!(ratio <V::Element>: 1 / 20);
    let p = V::splat(p);
    let mut i = 0;
    while i + l <= x.len() {
        let v: V = V::from_slice(&x[i..]).max(floor);
        (p * v.ln()).exp().copy_to_slice(&mut x[i..]);
        i += l;
    }
    // A partial last vector, padded with the floor.
    if i < x.len() {
        let mut v: V = floor;
        for j in 0..x.len() - i {
            v = v.insertv(j, x[i + j]);
        }
        let y = (p * v.max(floor).ln()).exp();
        for j in 0..x.len() - i {
            x[i + j] = y.extractv(j);
        }
    }
}


/// `r[l] = unbias[l] sum_k y[k] y[k + l] / sum_k y[k]^2` for every `l < acf.len()`, with
/// `y = (history - mean) mask` written to `y` (zero past the history, and padded so
/// whole-vector loads stay in bounds).
///
/// Eight lags per pass share each load of `y[k]` and keep eight independent FMA chains.
#[thermite::dispatch(V, outline)]
fn autocorrelation<V: FloatVector>(
    history: &[V::Element],
    mask: &[V::Element],
    y: &mut [V::Element],
    unbias: &[V::Element],
    acf: &mut [V::Element],
) {
    const BLOCK: usize = 8;
    let w = V::LANES;
    let span = history.len();
    let lags = acf.len().div_ceil(BLOCK) * BLOCK;
    assert!(
        span.is_multiple_of(w)
            && mask.len() == span
            && y.len() >= span + lags + w
            && acf.len().is_multiple_of(w)
            && unbias.len() == acf.len(),
        "malformed autocorrelation layout"
    );
    // Mean over the valid (unmasked) history. The masked tail is zero.
    let (mut sum, mut count) = (V::ZERO, V::ZERO);
    let mut k = 0;
    while k < span {
        sum += V::from_slice(&history[k..]);
        count += V::from_slice(&mask[k..]);
        k += w;
    }
    let mean = V::splat(sum.sum_elements() / count.sum_elements());
    let mut k = 0;
    while k < span {
        ((V::from_slice(&history[k..]) - mean) * V::from_slice(&mask[k..])).copy_to_slice(&mut y[k..]);
        k += w;
    }
    let p = y.as_ptr();
    let mut l = 0;
    while l < lags {
        let mut acc = [V::ZERO; BLOCK];
        let mut k = 0;
        while k < span {
            // SAFETY: k + l + i + w <= span + lags <= y.len().
            unsafe {
                let x = V::load(p.add(k));
                let q = p.add(k + l);
                acc[0] = x.mul_adde(V::load(q), acc[0]);
                acc[1] = x.mul_adde(V::load(q.add(1)), acc[1]);
                acc[2] = x.mul_adde(V::load(q.add(2)), acc[2]);
                acc[3] = x.mul_adde(V::load(q.add(3)), acc[3]);
                acc[4] = x.mul_adde(V::load(q.add(4)), acc[4]);
                acc[5] = x.mul_adde(V::load(q.add(5)), acc[5]);
                acc[6] = x.mul_adde(V::load(q.add(6)), acc[6]);
                acc[7] = x.mul_adde(V::load(q.add(7)), acc[7]);
            }
            k += w;
        }
        let mut i = 0;
        while i < BLOCK && l + i < acf.len() {
            acf[l + i] = acc[i].sum_elements();
            i += 1;
        }
        l += BLOCK;
    }
    let zero = acf[0];
    if zero > V::Element::ZERO {
        let inv = V::splat(V::Element::ONE / zero);
        let mut l = 0;
        while l < acf.len() {
            (V::from_slice(&acf[l..]) * V::from_slice(&unbias[l..]) * inv).copy_to_slice(&mut acf[l..]);
            l += w;
        }
    }
}
