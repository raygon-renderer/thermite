//! Real-time musical key and tuning estimation, causal and with no learned model.
//!
//! [`KeyDetector`] follows one mono stream:
//!
//! 1. A long Hann-windowed FFT ([`fft_len`] samples, about a third of a second) every
//!    quarter window.
//! 2. Tuning: the circular mean of every spectral peak's offset from the nearest
//!    equal-tempered pitch, weighted by magnitude and averaged over time (Dressler and
//!    Streich, "Tuning Frequency Estimation Using Circular Statistics", ISMIR 2007).
//!    It is the deviation from A4 = 440 Hz within half a semitone, in cents. A larger
//!    shift is a different key.
//! 3. A semitone spectrum on the tuned grid, then a past-only median over the last few
//!    frames per semitone, which drops drums and other short broadband sounds
//!    (FitzGerald, "Harmonic/Percussive Separation Using Median Filtering", DAFx 2010).
//! 4. Log compression and running standardisation across frequency (Mauch and Dixon,
//!    "Approximate Note Transcription for the Improved Identification of Difficult
//!    Chords", ISMIR 2010), which keeps the notes and discards timbre.
//! 5. Folding into a 12-bin chroma, averaged over time.
//! 6. Scoring the 24 keys against a [`KeyProfile`] under a [`Metric`]
//!    (Krumhansl-Schmuckler when the profile is Krumhansl-Kessler's and the metric is
//!    correlation).
//!
//! It reports three decisions, which can disagree while the music is ambiguous:
//! - [`key`](KeyDetector::key), the best key for the averaged chroma.
//! - [`cumulative_key`](KeyDetector::cumulative_key), the key whose wins over the
//!   runner-up add up to the most (Izmirli, "Template Based Key Finding from Audio",
//!   ICMC 2005; Peeters, "Chroma-Based Estimation of Musical Key from Audio-Signal
//!   Analysis", ISMIR 2006).
//! - [`hmm_key`](KeyDetector::hmm_key), a forward filter over keys that changes key only
//!   on lasting evidence (after Chai and Vercoe, "Detection of Key Change in Classical
//!   Piano Music", ISMIR 2005).
//!
//! [`tonic`](KeyDetector::tonic) splits the averaged decision into a tonic and a mode with separate confidences.
//!
//! Expect the first estimate within seconds and a settled one after 15 to 30 seconds.
//! Fifth, relative (C major / A minor) and parallel (C major / C minor) confusions are
//! the common errors, and listeners themselves disagree on some songs.
//!
//! Lanes run along the data axis of each stage (FFT bins, semitone bands, keys).

mod kernels;
mod profile;

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use thermite::LargeInt;
use thermite::math::RealMath;
use thermite::prelude::*;

use thermite_dsp::conv::FftBackend;
use crate::rhythm::{apply_window, hann, positive_finite};
use kernels::{REACH, compress, forward_step, magnitudes, median_rows, semitone_bands, tuning_evidence, whiten};
pub use profile::{Key, KeyProfile, KeyScorer, Metric, Mode};
use profile::positive;

/// `i` as an element.
#[inline(always)]
fn int<E: FloatElement>(i: LargeInt) -> E {
    E::from_int(i)
}

/// Lane 0 of a splatted scalar computation.
#[inline(always)]
fn lane0<V: GenericVector>(v: V) -> V::Element {
    v.extract::<0>()
}

/// The FFT length for `sample_rate`: the smallest power of two covering 0.3 s, which
/// separates semitones down to about 100 Hz (16384 at 44.1 and 48 kHz). At most
/// `$2^{24}$` (the largest every element type counts to exactly), at least 2 (also
/// for a rate that is not a number).
#[must_use]
pub fn fft_len<E: FloatElement>(sample_rate: E) -> usize {
    let span = sample_rate * const { E::ConstRatio::<3, 10>::VALUE };
    let mut n = 2;
    while n < (1 << 24) &&int::<E>(n as LargeInt) < span {
        n *= 2;
    }
    n
}

/// Why a key analyzer rejected its settings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum KeyError {
    /// The sample rate is not positive and finite.
    Rate,
    /// The hop is zero or longer than the analysis window.
    Hop,
    /// The median length is even.
    Median,
    /// `f_min` is not positive and below `f_max`, or the semitone bands span no more
    /// than an octave.
    Bands,
    /// No bin lies in the tuning range.
    TuningRange,
    /// A mode's profile weights have no positive sum, or (for [`Metric::Correlation`])
    /// are all equal.
    Profile,
}

impl fmt::Display for KeyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Rate => "sample rate must be positive and finite",
            Self::Hop => "hop must be in 1..=window length",
            Self::Median => "the median length must be odd",
            Self::Bands => "the bands must span more than an octave",
            Self::TuningRange => "no bin in the tuning range",
            Self::Profile => "degenerate key profile",
        })
    }
}

impl core::error::Error for KeyError {}

/// Settings for [`KeyDetector`].
#[derive(Clone, Copy, Debug)]
pub struct KeyParams<E> {
    /// Input sample rate in Hz.
    pub sample_rate: E,
    /// Samples between analysis frames.
    pub hop: usize,
    /// Lowest semitone band center in Hz.
    pub f_min: E,
    /// Highest semitone band center in Hz (clamped below Nyquist).
    pub f_max: E,
    /// Frequency range of the peaks the tuning is measured on, in Hz. Low partials
    /// are the reliable ones: the 5th and 7th harmonics of a note sit 14 and 31 cents
    /// from the equal-tempered grid.
    pub tuning_min: E,
    /// See [`tuning_min`](Self::tuning_min).
    pub tuning_max: E,
    /// Peaks weaker than this fraction of the strongest bin in the tuning range are
    /// ignored.
    pub peak_floor: E,
    /// Half-life of the tuning average, in seconds.
    pub tuning_half_life: E,
    /// Frames in the past-only median per semitone (odd, 1 turns it off).
    pub median: usize,
    /// `$\gamma$` in the compression `$\ln(1 + \gamma X)$` of the semitone spectrum,
    /// where a full-scale sinusoid has magnitude `$X = 1$`. 0 turns it off.
    pub compression: E,
    /// Whether to standardise the semitone spectrum across frequency.
    pub whiten: bool,
    /// Frames whose strongest semitone band (after the median) is below this magnitude
    /// are silence: they leave the chroma and the key unchanged.
    pub silence: E,
    /// Time constant of the chroma average and the cumulative scores, in seconds.
    pub key_time: E,
    /// Key profile.
    pub profile: KeyProfile<E>,
    /// How chroma is compared with the profile.
    pub metric: Metric,
    /// Mean time [`KeyDetector::hmm_key`] expects between key changes, in seconds.
    pub dwell: E,
    /// How sharply one frame's scores separate the keys in the forward filter: the
    /// emission is `$e^{\beta r}$` for a frame score `$r$`.
    pub sharpness: E,
}

impl<E: FloatElement> KeyParams<E> {
    /// Defaults for `sample_rate` with an FFT of `fft_len` samples: hop `fft_len / 4`,
    /// bands 100 Hz to 5 kHz, tuning from peaks at 100 Hz to 1 kHz down to 1% of the
    /// strongest, with a 10 s half-life, a 5-frame median, `$\gamma = 1000$`,
    /// standardisation on, silence below 0.001, a 20 s key average, Temperley's profile
    /// with correlation, and a forward filter expecting a key change per 60 s with
    /// sharpness 1/2.
    #[must_use]
    pub fn new(sample_rate: E, fft_len: usize) -> Self {
        Self {
            sample_rate,
            hop: fft_len / 4,
            f_min: int(100),
            f_max: int(5000),
            tuning_min: int(100),
            tuning_max: int(1000),
            peak_floor: const { E::ConstRatio::<1, 100>::VALUE },
            tuning_half_life: int(10),
            median: 5,
            compression: int(1000),
            whiten: true,
            silence: const { E::ConstRatio::<1, 1000>::VALUE },
            key_time: int(20),
            profile: KeyProfile::temperley(),
            metric: Metric::Correlation,
            dwell: int(60),
            sharpness: const { <E as FloatElement>::ConstRatio::<1, 2>::VALUE },
        }
    }
}

/// A key decision with its strength.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KeyEstimate<E> {
    /// The key.
    pub key: Key,
    /// Its score: the profile metric, the cumulative margin or the filter probability,
    /// depending on the decision.
    pub score: E,
    /// How far it leads the runner-up on the same scale: the confidence.
    pub margin: E,
}

/// The tonal center and the mode, judged separately: music built on power chords (root
/// and fifth, no third) can have a clear tonic and an unclear mode.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TonicEstimate<E> {
    /// Tonic pitch class in `0..12`, C = 0.
    pub tonic: u8,
    /// The tonic's score: the better of its major and minor key scores.
    pub score: E,
    /// How far it leads the next best tonic: the tonic's confidence.
    pub margin: E,
    /// The better-scoring mode on this tonic.
    pub mode: Mode,
    /// How far that mode leads the other on this tonic: the mode's confidence.
    pub mode_margin: E,
}

/// Causal key and tuning estimator for one mono stream: see the [module docs](self).
///
/// Feed it audio in blocks of any length with [`process`](Self::process) and read the
/// estimates at any time. Nothing allocates after [`new`](Self::new).
pub struct KeyDetector<V: FloatVector, F> {
    fft: F,
    hop: usize,
    window: Vec<V::Element>,
    /// The last window of input, oldest first.
    input: Vec<V::Element>,
    fill: usize,
    time: Vec<V::Element>,
    re: Vec<V::Element>,
    im: Vec<V::Element>,
    mag: Vec<V::Element>,
    lmag: Vec<V::Element>,
    /// Bin pitch in semitones from A4, a large value at DC and past the last bin.
    pitch: Vec<V::Element>,
    inv_k: Vec<V::Element>,
    /// Bins the magnitude is computed for.
    bins: usize,
    tune_lo: usize,
    tune_hi: usize,
    peak_floor: V::Element,
    /// Semitone bands: bin ranges, centers in semitones from A4, and band 0's pitch
    /// class.
    start: Vec<usize>,
    len: Vec<usize>,
    centers: Vec<V::Element>,
    pc0: usize,
    /// Band count, and its vector-padded length.
    nb: usize,
    stride: usize,
    /// The last `slots` semitone spectra, `stride` each, written round-robin.
    ring: Vec<V::Element>,
    slots: usize,
    /// Median output with [`REACH`] guards before and enough after for the whitening.
    harmonic: Vec<V::Element>,
    mean: Vec<V::Element>,
    sd: Vec<V::Element>,
    white: Vec<V::Element>,
    hamming: [V::Element; 2 * REACH + 1],
    compression: V::Element,
    whiten: bool,
    silence: V::Element,
    tuning_alpha: V::Element,
    /// Averaged `[cos, sin, weight]` tuning evidence.
    tuning: [V::Element; 3],
    key_alpha: V::Element,
    chroma: [V::Element; 12],
    total: [V::Element; 12],
    frame_chroma: [V::Element; 12],
    scorer: KeyScorer<V>,
    scores: Vec<V::Element>,
    frame_scores: Vec<V::Element>,
    cumulative: Vec<V::Element>,
    alpha: Vec<V::Element>,
    live: Vec<V::Element>,
    stay: V::Element,
    leave: V::Element,
    sharpness: V::Element,
    frames: u64,
    voiced: u64,
}

// RULE ZERO: per-frame control and construction. The methods below do scalar element
// work (one-lane `log2` / `cos_pi` / `exp` at construction) and pass `V` to the
// dispatched kernels in `kernels.rs` plus `hann` / `apply_window`.
impl<V: RealMath, F: FftBackend<V::Element>> KeyDetector<V, F> {
    /// A detector with `fft.len()` as its window length.
    ///
    /// # Panics
    ///
    /// If the hop is zero or longer than the window, `median` is even, the bands span
    /// less than an octave and a semitone (needed by the standardisation), or the
    /// tuning range has no bin.
    #[must_use]
    pub fn new(fft: F, params: &KeyParams<V::Element>) -> Self {
        match Self::try_new(fft, params) {
            Ok(detector) => detector,
            Err(e) => panic!("{e}"),
        }
    }

    /// [`Self::new`], reporting invalid settings instead of panicking.
    ///
    /// # Errors
    ///
    /// If the sample rate is not positive and finite, the hop is zero or longer than the
    /// window, `median` is even, the bands span less than an octave and a semitone, the
    /// tuning range has no bin, or the key profile is degenerate.
    pub fn try_new(fft: F, params: &KeyParams<V::Element>) -> Result<Self, KeyError> {
        type E<V> = <V as GenericVector>::Element;
        let n = fft.len();
        let l = V::LANES;
        if !positive_finite(params.sample_rate) {
            return Err(KeyError::Rate);
        }
        if !(params.hop > 0 && params.hop <= n) {
            return Err(KeyError::Hop);
        }
        if params.median % 2 != 1 {
            return Err(KeyError::Median);
        }
        if !(params.f_min > E::<V>::ZERO && params.f_min < params.f_max) {
            return Err(KeyError::Bands);
        }
        let bins = n / 2 + 1;
        let df = params.sample_rate / int(n as LargeInt);
        let a4 = int::<E<V>>(440);
        let twelve = int::<E<V>>(12);
        let far = int::<E<V>>(1 << 20);

        // Semitones from A4 of `f` Hz.
        let semis = |f: E<V>| lane0((V::splat(f / a4)).log2()) * twelve;

        // Band centers: whole semitones from A4 between f_min and f_max.
        let nyquist = params.sample_rate * const { <E<V> as FloatElement>::ConstRatio::<1, 2>::VALUE };
        let top = if params.f_max < nyquist { params.f_max } else { nyquist };
        let (lo_s, hi_s) = (semis(params.f_min), semis(top));
        let mut s: LargeInt = -128;
        while int::<E<V>>(s) < lo_s {
            s += 1;
        }
        let first = s;
        let mut centers = Vec::new();
        while int::<E<V>>(s) <= hi_s {
            centers.push(int::<E<V>>(s));
            s += 1;
        }
        let nb = centers.len();
        if nb <= 2 * REACH {
            return Err(KeyError::Bands);
        }
        // A4 is pitch class 9.
        let pc0 = (first + 9).rem_euclid(12) as usize;

        // Bin pitches.
        let mut pitch = vec![far; bins];
        let mut inv_k = vec![E::<V>::ZERO; bins];
        for k in 1..bins {
            pitch[k] = semis(int::<E<V>>(k as LargeInt) * df);
            inv_k[k] = E::<V>::ONE / int(k as LargeInt);
        }

        // Bin ranges: pitches within 1.5 semitones of the center, room for a half
        // semitone of tuning on top of the triangle.
        let reach = const { <E<V> as FloatElement>::ConstRatio::<3, 2>::VALUE };
        let (mut start, mut len) = (Vec::with_capacity(nb), Vec::with_capacity(nb));
        let mut k = 1;
        let mut used = 0;
        for &c in &centers {
            while k < bins && pitch[k] < c - reach {
                k += 1;
            }
            let mut e = k;
            while e < bins && pitch[e] <= c + reach {
                e += 1;
            }
            start.push(k);
            len.push((e - k).max(1).div_ceil(l) * l);
            used = used.max(k + (e - k).max(1).div_ceil(l) * l);
        }

        // Tuning range: bins from tuning_min, a whole number of vectors through
        // tuning_max.
        let mut tune_lo = 2;
        while tune_lo < bins && int::<E<V>>(tune_lo as LargeInt) * df < params.tuning_min {
            tune_lo += 1;
        }
        let mut tune_end = tune_lo;
        while tune_end < bins && int::<E<V>>(tune_end as LargeInt) * df <= params.tuning_max {
            tune_end += 1;
        }
        if tune_end <= tune_lo {
            return Err(KeyError::TuningRange);
        }
        let tune_hi = tune_lo + (tune_end - tune_lo).div_ceil(l) * l;
        // The tuning kernel reads `lmag` and `mag` up to a vector past `tune_hi`.
        let mag_len = used.max(tune_hi + 1 + l).max(bins).div_ceil(l) * l;
        let bins_used = used.max(tune_hi + 1 + l).min(mag_len);

        pitch.resize(mag_len + l, far);
        inv_k.resize(mag_len + l, E::<V>::ZERO);

        let stride = nb.div_ceil(l) * l;
        let slots = params.median;
        let mut hamming = [E::<V>::ZERO; 2 * REACH + 1];
        let mut sum = E::<V>::ZERO;
        for (j, h) in hamming.iter_mut().enumerate() {
            let c = lane0(V::splat(int::<E<V>>(j as LargeInt) / int(REACH as LargeInt)).cos_pi());
            *h = const { <E<V> as FloatElement>::ConstRatio::<54, 100>::VALUE } - const { <E<V> as FloatElement>::ConstRatio::<46, 100>::VALUE } * c;
            sum = sum + *h;
        }
        for h in &mut hamming {
            *h = *h / sum;
        }

        let frame = int::<E<V>>(params.hop as LargeInt) / params.sample_rate;
        // `1 - 2^(-frame / half_life)` and `1 - e^(-frame / tau)`.
        let tuning_alpha = -lane0((V::splat(-frame / params.tuning_half_life) * V::LN_2).exp_m1());
        let key_alpha = -lane0(V::splat(-frame / params.key_time).exp_m1());
        let stay = lane0(V::splat(-frame / params.dwell).exp());
        let leave = (E::<V>::ONE - stay) / int(23);

        let scorer = KeyScorer::try_new(&params.profile, params.metric)?;
        let ks = scorer.stride();
        let mut live = vec![E::<V>::ZERO; ks];
        let mut alpha = vec![E::<V>::ZERO; ks];
        for j in 0..Key::COUNT {
            live[j] = E::<V>::ONE;
            alpha[j] = E::<V>::ONE / int(Key::COUNT as LargeInt);
        }

        Ok(Self {
            fft,
            hop: params.hop,
            window: hann::<V>(n),
            input: vec![E::<V>::ZERO; n],
            fill: 0,
            time: vec![E::<V>::ZERO; n],
            re: vec![E::<V>::ZERO; mag_len.max(bins)],
            im: vec![E::<V>::ZERO; mag_len.max(bins)],
            mag: vec![E::<V>::ZERO; mag_len + l],
            lmag: vec![E::<V>::ZERO; mag_len + l],
            pitch,
            inv_k,
            bins: bins_used.div_ceil(l) * l,
            tune_lo,
            tune_hi,
            peak_floor: params.peak_floor,
            start,
            len,
            centers,
            pc0,
            nb,
            stride,
            ring: vec![E::<V>::ZERO; slots * stride],
            slots,
            harmonic: vec![E::<V>::ZERO; stride + 2 * REACH + l],
            mean: vec![E::<V>::ZERO; stride],
            sd: vec![E::<V>::ZERO; stride],
            white: vec![E::<V>::ZERO; stride],
            hamming,
            compression: params.compression,
            whiten: params.whiten,
            silence: params.silence,
            tuning_alpha,
            tuning: [E::<V>::ZERO; 3],
            key_alpha,
            chroma: [E::<V>::ZERO; 12],
            total: [E::<V>::ZERO; 12],
            frame_chroma: [E::<V>::ZERO; 12],
            scorer,
            scores: vec![E::<V>::ZERO; ks],
            frame_scores: vec![E::<V>::ZERO; ks],
            cumulative: vec![E::<V>::ZERO; ks],
            alpha,
            live,
            stay,
            leave,
            sharpness: params.sharpness,
            frames: 0,
            voiced: 0,
        })
    }

    /// Analyzes `input`, the stream's next samples.
    pub fn process(&mut self, mut input: &[V::Element]) {
        while !input.is_empty() {
            let n = self.window.len();
            let take = input.len().min(self.hop - self.fill);
            let at = n - self.hop + self.fill;
            self.input[at..at + take].copy_from_slice(&input[..take]);
            self.fill += take;
            input = &input[take..];
            if self.fill == self.hop {
                self.fill = 0;
                self.frame();
                self.input.copy_within(self.hop.., 0);
            }
        }
    }

    /// Clears the input, the averages and the estimates, keeping the settings.
    pub fn reset(&mut self) {
        type E<V> = <V as GenericVector>::Element;
        self.input.fill(E::<V>::ZERO);
        self.ring.fill(E::<V>::ZERO);
        self.fill = 0;
        self.tuning = [E::<V>::ZERO; 3];
        self.chroma = [E::<V>::ZERO; 12];
        self.total = [E::<V>::ZERO; 12];
        self.scores.fill(E::<V>::ZERO);
        self.cumulative.fill(E::<V>::ZERO);
        for j in 0..Key::COUNT {
            self.alpha[j] = E::<V>::ONE / int(Key::COUNT as LargeInt);
        }
        self.frames = 0;
        self.voiced = 0;
    }

    /// The best key for the averaged chroma, with its score and its lead over the
    /// second best. `None` before the first frame with sound.
    #[must_use]
    pub fn key(&self) -> Option<KeyEstimate<V::Element>> {
        (self.voiced > 0).then(|| best_two(&self.scores))
    }

    /// The tonic and the mode of the averaged chroma, each with its own confidence: a
    /// tonic scores the better of its two keys. For generated sound that should fit the
    /// music, the tonic and its fifth are safe whenever `margin` is clear, and the
    /// third only when `mode_margin` is too.
    #[must_use]
    pub fn tonic(&self) -> Option<TonicEstimate<V::Element>> {
        if self.voiced == 0 {
            return None;
        }
        let s = &self.scores;
        let mut best = [V::Element::ZERO; 12];
        for t in 0..12 {
            best[t] = if s[t] > s[12 + t] { s[t] } else { s[12 + t] };
        }
        let (mut b, mut r) = (0, 1);
        if best[1] > best[0] {
            (b, r) = (1, 0);
        }
        for t in 2..12 {
            if best[t] > best[b] {
                (b, r) = (t, b);
            } else if best[t] > best[r] {
                r = t;
            }
        }
        let (major, minor) = (s[b], s[12 + b]);
        let (mode, mode_margin) = if major >= minor {
            (Mode::Major, major - minor)
        } else {
            (Mode::Minor, minor - major)
        };
        Some(TonicEstimate { tonic: b as u8, score: best[b], margin: best[b] - best[r], mode, mode_margin })
    }

    /// The key that most often beat the runner-up for the averaged chroma, weighted by
    /// how far and decayed with the key time. `score` is its accumulated lead.
    #[must_use]
    pub fn cumulative_key(&self) -> Option<KeyEstimate<V::Element>> {
        (self.voiced > 0).then(|| best_two(&self.cumulative))
    }

    /// The most probable key of the forward filter over keys, with its probability.
    #[must_use]
    pub fn hmm_key(&self) -> Option<KeyEstimate<V::Element>> {
        (self.voiced > 0).then(|| best_two(&self.alpha))
    }

    /// Every key's score for the averaged chroma, by [`Key::index`].
    #[must_use]
    pub fn scores(&self) -> &[V::Element] {
        &self.scores[..Key::COUNT]
    }

    /// Every key's probability in the forward filter, by [`Key::index`].
    #[must_use]
    pub fn hmm_probabilities(&self) -> &[V::Element] {
        &self.alpha[..Key::COUNT]
    }

    /// The tuning: the deviation of the music's A4 from 440 Hz, in cents within
    /// `-50..=50`. 0 before any peak has been seen.
    #[must_use]
    pub fn tuning(&self) -> V::Element {
        let [c, s, _] = self.tuning;
        lane0(V::splat(s).atan2(V::splat(c)) * V::FRAC_1_TAU) * int(100)
    }

    /// How consistently the peaks agree on the tuning, in `0..=1`: near 1 for steady
    /// in-tune tones, low for noise or heavy vibrato.
    #[must_use]
    pub fn tuning_confidence(&self) -> V::Element {
        let [c, s, w] = self.tuning;
        if !positive(w) {
            return V::Element::ZERO;
        }
        lane0(V::splat(c).mul_adde(V::splat(c), V::splat(s * s)).sqrt()) / w
    }

    /// The averaged chroma, C first (scaled as the standardised spectrum).
    #[must_use]
    pub fn chroma(&self) -> &[V::Element; 12] {
        &self.chroma
    }

    /// The mean chroma of every frame with sound since the start or the last reset, C
    /// first: a recording's chroma for training a profile with
    /// [`KeyProfile::mean_of`].
    #[must_use]
    pub fn track_chroma(&self) -> [V::Element; 12] {
        let mut out = self.total;
        if self.voiced > 0 {
            let inv = V::Element::ONE / int(self.voiced as LargeInt);
            for c in &mut out {
                *c = *c * inv;
            }
        }
        out
    }

    /// Frames analyzed so far, and how many of them had sound.
    #[must_use]
    pub fn frames(&self) -> (u64, u64) {
        (self.frames, self.voiced)
    }

    /// Samples between frames.
    #[must_use]
    pub fn hop(&self) -> usize {
        self.hop
    }

    /// One frame of the window in `input`.
    fn frame(&mut self) {
        type E<V> = <V as GenericVector>::Element;
        self.frames += 1;
        apply_window::<V>(&self.input, &self.window, &mut self.time);
        let bins = self.window.len() / 2 + 1;
        self.fft.forward(&self.time, &mut self.re[..bins], &mut self.im[..bins]);
        magnitudes::<V>(&self.re, &self.im, &mut self.mag[..self.bins]);

        // Tuning, from this frame's peaks relative to its strongest bin in range.
        let mut strongest = E::<V>::ZERO;
        for &m in &self.mag[self.tune_lo..self.tune_hi] {
            if m > strongest {
                strongest = m;
            }
        }
        let z = tuning_evidence::<V>(
            &self.mag,
            &mut self.lmag,
            &self.pitch,
            &self.inv_k,
            self.tune_lo,
            self.tune_hi,
            strongest * self.peak_floor,
        );

        // Semitone spectrum on the tuning so far.
        let slot = (self.frames % self.slots as u64) as usize * self.stride;
        let offset = self.tuning() * const { <E<V> as FloatElement>::ConstRatio::<1, 100>::VALUE };
        let loudest = semitone_bands::<V>(
            &self.mag,
            &self.pitch,
            &self.start,
            &self.len,
            &self.centers,
            offset,
            &mut self.ring[slot..slot + self.stride],
        );
        if loudest >= self.silence {
            for i in 0..3 {
                self.tuning[i] = self.tuning_alpha * (z[i] - self.tuning[i]) + self.tuning[i];
            }
        }

        let (nb, stride) = (self.nb, self.stride);
        let held = median_rows::<V>(&self.ring, self.slots, &mut self.harmonic[REACH..REACH + stride]);
        if held < self.silence {
            return;
        }
        if self.compression > E::<V>::ZERO {
            compress::<V>(&mut self.harmonic[REACH..REACH + stride], self.compression);
        }
        // Padding past the bands stays out of the whitening window.
        self.harmonic[REACH + nb..].fill(E::<V>::ZERO);
        let spectrum: &[E<V>] = if self.whiten {
            whiten::<V>(&self.harmonic, nb, &self.hamming, &mut self.mean, &mut self.sd, &mut self.white);
            &self.white
        } else {
            &self.harmonic[REACH..]
        };
        self.frame_chroma = [E::<V>::ZERO; 12];
        let mut pc = self.pc0;
        for &v in &spectrum[..nb] {
            self.frame_chroma[pc] = self.frame_chroma[pc] + v;
            pc = if pc == 11 { 0 } else { pc + 1 };
        }
        self.voiced += 1;
        let a = self.key_alpha;
        for i in 0..12 {
            let f = self.frame_chroma[i];
            self.chroma[i] = a * (f - self.chroma[i]) + self.chroma[i];
            self.total[i] = self.total[i] + f;
        }

        // Averaged chroma: scores, and a cumulative lead for the winner.
        self.scorer.scores_padded(&self.chroma, &mut self.scores);
        let best = best_two(&self.scores);
        let keep = E::<V>::ONE - a;
        for c in &mut self.cumulative[..Key::COUNT] {
            *c = *c * keep;
        }
        let w = best.key.index();
        self.cumulative[w] = self.cumulative[w] + best.margin;

        // This frame's chroma: the forward filter's evidence.
        self.scorer.scores_padded(&self.frame_chroma, &mut self.frame_scores);
        let mut r_max = self.frame_scores[0];
        for &r in &self.frame_scores[1..Key::COUNT] {
            if r > r_max {
                r_max = r;
            }
        }
        forward_step::<V>(
            &mut self.alpha,
            &self.frame_scores,
            &self.live,
            r_max,
            self.sharpness,
            self.stay,
            self.leave,
        );
    }
}

/// The largest of the first 24 values and its lead over the second.
fn best_two<E: FloatElement>(v: &[E]) -> KeyEstimate<E> {
    let (mut b, mut s) = (0, 1);
    if v[1] > v[0] {
        (b, s) = (1, 0);
    }
    for j in 2..Key::COUNT {
        if v[j] > v[b] {
            (b, s) = (j, b);
        } else if v[j] > v[s] {
            s = j;
        }
    }
    KeyEstimate { key: Key::from_index(b), score: v[b], margin: v[b] - v[s] }
}
