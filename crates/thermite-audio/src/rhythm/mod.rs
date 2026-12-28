//! Real-time tempo and beat tracking from audio, causal and with no learned model.
//!
//! [`BeatTracker`] chains four stages, each usable alone:
//!
//! 1. [`SpectralFlux`]: an onset-strength function, one value per hop and band group,
//!    from a log-filterbank spectrum (SuperFlux).
//! 2. [`Tempogram`]: the causal Fourier tempogram of the last few seconds of onset
//!    strength, on a logarithmic tempo axis, one per band group.
//! 3. [`Meter`]: bar-level evidence, how much the onset pattern repeats after one, two
//!    and four beats of each tempo, over a longer window.
//! 4. [`Plp`]: the predominant local pulse, windowed sinusoids at the chosen tempo and
//!    phase overlap-added frame by frame. Its peaks are the beats, and its future half
//!    predicts the next ones, so beats can be reported ahead of time.
//!
//! The pipeline is the real-time PLP beat tracker of Meier, Chiu and Muller ("A
//! Real-Time Beat Tracking System with Zero Latency and Enhanced Controllability",
//! TISMIR 7(1), 2024), on a hand-designed onset function instead of their recurrent
//! network. Between the tempogram and the PLP, [`BeatTracker`] picks the tempo with a
//! log-normal tempo prior, octave-harmonic support, bar-level evidence, smoothing and
//! hysteresis, against the octave and syncopation errors a bare tempogram maximum
//! makes.
//!
//! Lanes run along the data axis of each stage (filterbank bands, tempo bins, PLP
//! frames), not voices: one tracker follows one mono stream.

mod clock;
mod meter;
mod onset;
mod plp;
mod tempogram;

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use thermite::LargeInt;
use thermite::math::RealMath;
use thermite::prelude::*;

use thermite_dsp::conv::FftBackend;

pub use clock::BeatClock;
pub use meter::Meter;

use clock::whole_part;
pub use onset::{OnsetParams, SpectralFlux};
pub(crate) use onset::{apply_window, hann};

/// Onset band groups, each with its own tempogram (see [`OnsetParams::splits`]).
pub const GROUPS: usize = 3;
pub use plp::Plp;
pub use tempogram::{TempoParams, Tempogram};


/// `i` as an element.
#[inline(always)]
fn int<E: FloatElement>(i: LargeInt) -> E {
    E::from_int(i)
}


/// Tempo bins the fine tempo estimate may stray from the chosen peak.
const REACH: usize = 3;

/// `|re + i im|`.
#[inline(always)]
fn magnitude<V: FloatVector>(re: V::Element, im: V::Element) -> V::Element {
    lane0(V::splat(re).mul_adde(V::splat(re), V::splat(im * im)).sqrt())
}

/// One half as an element.
#[inline(always)]
fn half<E: FloatElement>() -> E {
    const { E::ConstRatio::<1, 2>::VALUE }
}

/// Lane 0 of a splatted scalar computation.
#[inline(always)]
fn lane0<V: GenericVector>(v: V) -> V::Element {
    v.extract::<0>()
}

/// Whether `x` is positive and finite.
pub(crate) fn positive_finite<E: FloatElement>(x: E) -> bool {
    x > E::ZERO && x - x == E::ZERO
}

/// Why a rhythm analyzer rejected its settings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum RhythmError {
    /// The sample rate or the onset frame rate is not positive and finite.
    Rate,
    /// The hop is zero or longer than the analysis window.
    Hop,
    /// The onset lag is zero.
    Lag,
    /// `f_min` or `bands_per_octave` is not positive, or the filterbank gets fewer than
    /// one band between `f_min` and `f_max`.
    Bands,
    /// The tempo range is empty or not positive, or has no bins per octave.
    TempoRange,
    /// `bpm_max` reaches half the onset frame rate.
    TempoTooFast,
    /// The tempogram window spans fewer than two frames, or is not finite.
    TempoWindow,
    /// The lookahead reaches half the tempogram window.
    Lookahead,
    /// The metrical window does not hold twice four beats of the slowest tempo.
    MetricalWindow,
    /// The PLP half window spans fewer than two frames.
    PlpWindow,
    /// The beat clock's time constant is not positive.
    PhaseSmoothing,
}

impl fmt::Display for RhythmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Rate => "sample and frame rates must be positive and finite",
            Self::Hop => "hop must be in 1..=window length",
            Self::Lag => "lag must be at least one frame",
            Self::Bands => "no filterbank band between f_min and f_max",
            Self::TempoRange => "tempo range must be positive and nonempty, with a bin per octave or more",
            Self::TempoTooFast => "bpm_max must stay below half the onset frame rate",
            Self::TempoWindow => "tempogram window must span at least two frames",
            Self::Lookahead => "lookahead must be shorter than half the tempogram window",
            Self::MetricalWindow => "metrical window must hold twice four beats of the slowest tempo",
            Self::PlpWindow => "PLP half window must span at least two frames",
            Self::PhaseSmoothing => "phase smoothing must be positive",
        })
    }
}

impl core::error::Error for RhythmError {}

/// Settings for [`BeatTracker`].
#[derive(Clone, Copy, Debug)]
pub struct TrackerParams<E> {
    /// Onset function settings.
    pub onset: OnsetParams<E>,
    /// Tempo range, resolution and analysis window.
    pub tempo: TempoParams<E>,
    /// Frames between the newest analyzed frame and the beat decision line, each one
    /// reporting beats a hop earlier. At 1 (the default) a beat is reported no later
    /// than it happens. More compensates output latency, at some accuracy.
    pub lookahead: usize,
    /// Center of the log-normal tempo prior, in BPM.
    pub prior_bpm: E,
    /// Standard deviation of the tempo prior, in octaves.
    pub prior_octaves: E,
    /// Weight of the tempo one octave up in a tempo's score.
    pub harmonic: E,
    /// Exponent of bar-level evidence in a tempo's score ([`Meter::factors`]): how much
    /// the onsets repeat after one, two and four of its beats. It tells a tempo whose
    /// beats group into bars from a stronger syncopated pulse at another rate (a 3-3-2
    /// kick pattern repeats every 3 sixteenths). 0 turns it off.
    pub metrical: E,
    /// Window of the bar-level autocorrelation, in seconds: at least eight beats of
    /// the slowest tempo.
    pub metrical_window: E,
    /// Time constant of the tempogram smoothing, in seconds.
    pub smoothing: E,
    /// Time constant of the tempo average within a tempogram bin, in seconds: longer
    /// holds a steady tempo steadier, shorter follows drifting tempi faster.
    pub tempo_smoothing: E,
    /// How much a tempo away from the current one must outscore it to take over.
    pub switch_ratio: E,
    /// How long it must keep doing so, in seconds. 2^17 frames or more (infinity included)
    /// means never.
    pub switch_time: E,
    /// Smallest PLP peak (in `0..=1`) reported as a beat ([`BeatSource::Plp`]).
    pub min_stability: E,
    /// Which stage decides the reported beats.
    pub source: BeatSource,
    /// Time constant of the beat clock's phase-locked loop at full periodicity, in
    /// seconds. It lengthens as the onsets get less periodic.
    pub phase_smoothing: E,
    /// How long the clock tolerates more than a quarter beat of phase error before it
    /// jumps to the measured phase, in seconds.
    pub relock_time: E,
}

/// Where [`BeatTracker`]'s beats come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BeatSource {
    /// The [`BeatClock`]: evenly spaced beats, phase corrected gradually, kept through
    /// passages without onsets. For syncing generated sound.
    Clock,
    /// Peaks of the [`Plp`] on the decision line, as in the real-time PLP paper: they
    /// follow each new kernel at once, and stop where the pulse fades.
    Plp,
}

impl<E: FloatElement> TrackerParams<E> {
    /// Defaults for `sample_rate`: [`OnsetParams::new`], [`TempoParams::new`], prior at
    /// 120 BPM with one octave deviation, harmonic weight 1/2, bar-level exponent 3 over
    /// 12 s, 1 s tempogram and 1.5 s tempo smoothing, a tempo change after 1 s at a 25%
    /// higher score, beats from the beat clock with 1 s phase smoothing (or PLP peaks of
    /// 0.1), lookahead 1. Follows live tempo drift and recovers soon after a break or a
    /// sudden change. [`steady`](Self::steady) trades that for evener beat spacing.
    ///
    /// The tempogram searches to twice `bpm_max`, which must stay below half the onset
    /// frame rate: at sample rates where a hop of 512 is too long for that (8192 Hz and
    /// below), the hop is halved until it fits.
    #[must_use]
    pub fn new(sample_rate: E) -> Self {
        let mut onset = OnsetParams::new(sample_rate);
        let tempo = TempoParams::new();
        while onset.hop > 1 && !(tempo.bpm_max * int(2) < sample_rate / int(onset.hop as LargeInt) * int(30)) {
            onset.hop /= 2;
        }
        Self {
            onset,
            tempo,
            lookahead: 1,
            prior_bpm: int(120),
            prior_octaves: E::ONE,
            harmonic: half::<E>(),
            metrical: int(3),
            metrical_window: int(12),
            smoothing: E::ONE,
            tempo_smoothing: const { E::ConstRatio::<3, 2>::VALUE },
            switch_ratio: E::from_ratio(5, 4),
            switch_time: E::ONE,
            min_stability: E::from_ratio(1, 10),
            source: BeatSource::Clock,
            phase_smoothing: E::ONE,
            relock_time: int(2),
        }
    }

    /// [`new`](Self::new) with slower tempo (4 s) and phase (2 s) smoothing: evener beat
    /// spacing on music that holds a steady tempo, at the cost of lagging live tempo
    /// drift and recovering later after a break or a sudden change.
    #[must_use]
    pub fn steady(sample_rate: E) -> Self {
        Self {
            tempo_smoothing: int(4),
            phase_smoothing: int(2),
            ..Self::new(sample_rate)
        }
    }
}

/// A beat reported by [`BeatTracker`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Beat<E> {
    /// Input sample the beat falls on, before [`offset`](Self::offset): counted from the
    /// first sample given to the tracker.
    pub sample: i64,
    /// Sub-frame correction in samples (within half a hop), to add to `sample`.
    pub offset: E,
    /// Input samples consumed when the beat was reported. Beats with `sample >=
    /// emitted` were predicted ahead of time.
    pub emitted: u64,
    /// Tempo at the time, in BPM.
    pub bpm: E,
    /// The PLP peak height in `0..=1`: near 1 when the recent kernels agree.
    pub stability: E,
}

/// Causal tempo and beat tracker for one mono stream: see the [module docs](self).
///
/// Feed it audio in blocks of any length with [`process`](Self::process). It reports
/// beats as they are decided, by default before they sound. Between beats,
/// [`bpm`](Self::bpm), [`strength`](Self::strength) and [`next_beat`](Self::next_beat)
/// give the current tempo, how periodic the recent onsets are, and the predicted next
/// beat. Expect a few seconds to lock on after a start or a tempo change.
pub struct BeatTracker<V: FloatVector, F> {
    onset: SpectralFlux<V, F>,
    tempogram: Tempogram<V, GROUPS>,
    /// Per-bin periodicity of the groups combined, `sum_g (|C_gj| / spread_g)^2`.
    combined: Vec<V::Element>,
    /// Bar-level factor per bin ([`Meter::factors`]), multiplying the score. It is the same
    /// across an octave, so it leaves the octave choice to the rest of the score.
    support: Vec<V::Element>,
    plp: Plp<V>,
    meter: Meter<V>,
    clock: BeatClock<V::Element>,
    source: BeatSource,
    metrical: V::Element,
    lookahead: usize,
    /// Smoothed `|C_j|`, padded with zeros an octave past the last bin.
    salience: Vec<V::Element>,
    prior: Vec<V::Element>,
    score: Vec<V::Element>,
    alpha: V::Element,
    tempo_alpha: V::Element,
    harmonic: V::Element,
    switch_ratio: V::Element,
    switch_frames: usize,
    min_stability: V::Element,
    /// Tempo bins within the range (the tempogram has an octave more).
    bins: usize,
    current: Option<usize>,
    challenger: usize,
    challenge: usize,
    /// Last analyzed frame, and the decision frame of the last beat.
    frame: u64,
    last_beat: Option<u64>,
    bpm: V::Element,
    freq: V::Element,
    /// Running mean of the phase-advance phasors.
    advance: (V::Element, V::Element),
    /// The last frame's coefficient at the tempo estimate.
    previous: Option<(V::Element, V::Element)>,
    strength: V::Element,
    /// Peak-held onset strength and its 4 s average, the hold's per-frame decay and the
    /// average's weight, and each tempogram-window frame's activity (newest first).
    fast: V::Element,
    level: V::Element,
    fast_alpha: V::Element,
    level_alpha: V::Element,
    active: Vec<V::Element>,
}

// RULE ZERO: per-frame control and construction. The methods below do scalar element
// work, a few one-lane `lane0(V::splat(..))` evaluations per frame or at construction,
// and pass `V` to the dispatched slice kernels (`accumulate_squares`, `salience`, and
// those of the onset, tempogram, meter and PLP stages).
impl<V: RealMath, F: FftBackend<V::Element>> BeatTracker<V, F> {
    /// A tracker analyzing with `fft` (its length is the onset window, 2048 at 44.1 or
    /// 48 kHz is typical).
    ///
    /// # Panics
    ///
    /// On invalid stage settings (see [`SpectralFlux::new`], [`Tempogram::new`]), or a
    /// lookahead past the PLP window.
    #[must_use]
    pub fn new(fft: F, params: &TrackerParams<V::Element>) -> Self {
        match Self::try_new(fft, params) {
            Ok(tracker) => tracker,
            Err(e) => panic!("{e}"),
        }
    }

    /// [`Self::new`], reporting invalid settings instead of panicking.
    ///
    /// # Errors
    ///
    /// On invalid stage settings (see [`SpectralFlux::try_new`], [`Tempogram::try_new`],
    /// [`Meter::try_new`]), a lookahead past the PLP window, or a phase smoothing that is
    /// not positive.
    pub fn try_new(fft: F, params: &TrackerParams<V::Element>) -> Result<Self, RhythmError> {
        type E<V> = <V as GenericVector>::Element;
        let l = V::LANES;
        let onset = SpectralFlux::try_new(fft, &params.onset)?;
        let hop = onset.hop();
        let fps = params.onset.sample_rate / int(hop as LargeInt);
        // The tempogram runs an octave past the range, so a tempo in the top octave gets
        // its octave-up support like every other. Otherwise the top octave would lose
        // to its half tempo (a fast thrash beat read at half speed).
        let tempogram = Tempogram::<V, GROUPS>::try_new(
            fps,
            &TempoParams {
                bpm_max: params.tempo.bpm_max * int(2),
                ..params.tempo
            },
        )?;
        let n = tempogram.half_window();
        let plp = Plp::try_new(n)?;
        let lookahead = params.lookahead;
        if lookahead >= n {
            return Err(RhythmError::Lookahead);
        }

        // Selectable bins: those within the tempo range.
        let mut bins = 0;
        while bins < tempogram.bins() && tempogram.bpm(int(bins as LargeInt)) <= params.tempo.bpm_max {
            bins += 1;
        }
        let bpo = tempogram.bins_per_octave();
        let padded = bins.div_ceil(l) * l;
        let all = tempogram.bins().div_ceil(l) * l;
        let mut prior = vec![E::<V>::ZERO; padded];
        for (j, p) in prior.iter_mut().enumerate().take(bins) {
            let bpm = tempogram.bpm(int(j as LargeInt));
            let z = lane0(V::splat(bpm / params.prior_bpm).log2()) / params.prior_octaves;
            *p = lane0(V::splat(-(z * z) * half::<E<V>>()).exp());
        }
        let tempi: Vec<E<V>> = (0..bins).map(|j| tempogram.bpm(int(j as LargeInt))).collect();
        let meter = Meter::try_new(fps, params.metrical_window, &tempi, bpo)?;
        let alpha = E::<V>::ONE - lane0(V::splat(-E::<V>::ONE / (params.smoothing * fps)).exp());
        let tempo_alpha = E::<V>::ONE - lane0(V::splat(-E::<V>::ONE / (params.tempo_smoothing * fps)).exp());
        // Rounded up, at least 1.
        let switch = params.switch_time * fps;
        let switch_frames = if switch >= int(1 << 17) {
            usize::MAX
        } else {
            let whole = whole_part(switch);
            if int::<E<V>>(whole as LargeInt) < switch { whole + 1 } else { whole.max(1) }
        };
        if !(params.phase_smoothing > E::<V>::ZERO) {
            return Err(RhythmError::PhaseSmoothing);
        }

        let mut tracker = Self {
            onset,
            combined: vec![E::<V>::ZERO; all],
            support: vec![E::<V>::ZERO; padded],
            tempogram,
            plp,
            meter,
            clock: BeatClock::new(
                params.phase_smoothing * fps,
                whole_part(params.relock_time * fps).max(1),
            ),
            source: params.source,
            metrical: params.metrical,
            lookahead,
            salience: vec![E::<V>::ZERO; all + bpo + l],
            prior,
            score: vec![E::<V>::ZERO; padded],
            alpha,
            tempo_alpha,
            harmonic: params.harmonic,
            switch_ratio: params.switch_ratio,
            switch_frames,
            min_stability: params.min_stability,
            bins,
            current: None,
            challenger: 0,
            challenge: 0,
            frame: 0,
            last_beat: None,
            bpm: E::<V>::ZERO,
            freq: E::<V>::ZERO,
            advance: (E::<V>::ZERO, E::<V>::ZERO),
            previous: None,
            strength: E::<V>::ZERO,
            fast: E::<V>::ZERO,
            level: E::<V>::ZERO,
            // 10^(-1 / (0.75 fps)): a tenth after 0.75 s.
            fast_alpha: lane0(
                V::splat(-E::<V>::ONE / (const { <E<V> as FloatElement>::ConstRatio::<3, 4>::VALUE } * fps)).exp10(),
            ),
            level_alpha: E::<V>::ONE - lane0(V::splat(-E::<V>::ONE / (int::<E<V>>(4) * fps)).exp()),
            active: vec![E::<V>::ZERO; n + 1],
        };
        // No history yet: every tempo gets the floor factor.
        tracker.meter.factors(tracker.metrical, &mut tracker.support);
        Ok(tracker)
    }

    /// The onset stage.
    #[inline(always)]
    pub fn onset(&self) -> &SpectralFlux<V, F> {
        &self.onset
    }

    /// The tempogram stage: one onset function per band group.
    #[inline(always)]
    pub fn tempogram(&self) -> &Tempogram<V, GROUPS> {
        &self.tempogram
    }

    /// The beat clock. Its [`phase`](BeatClock::phase) is the beat phase at the input
    /// sample `onset().time(frames - 1)`, and it advances by
    /// [`freq`](BeatClock::freq) per hop: the beat grid a generator can follow.
    #[inline(always)]
    pub fn clock(&self) -> &BeatClock<V::Element> {
        &self.clock
    }

    /// The bar-level stage.
    #[inline(always)]
    pub fn meter(&self) -> &Meter<V> {
        &self.meter
    }

    /// The PLP stage.
    #[inline(always)]
    pub fn plp(&self) -> &Plp<V> {
        &self.plp
    }

    /// Frames between the newest analyzed frame and the beat decision line.
    #[inline(always)]
    pub fn lookahead(&self) -> usize {
        self.lookahead
    }

    /// Current tempo in BPM (0 before any onset).
    #[inline(always)]
    pub fn bpm(&self) -> V::Element {
        self.bpm
    }

    /// How periodic the recent onsets are at the current tempo, in `0..=1`: the
    /// tempogram magnitude over its bound ([`Tempogram::spread`]).
    #[inline(always)]
    pub fn strength(&self) -> V::Element {
        self.strength
    }

    /// The tempo-axis scores of the last frame (prior times smoothed tempogram with
    /// octave support), one per tempo bin.
    #[inline(always)]
    pub fn scores(&self) -> &[V::Element] {
        &self.score[..self.bins]
    }

    /// Clears all history and keeps the settings.
    pub fn reset(&mut self) {
        self.onset.reset();
        self.tempogram.reset();
        self.meter.reset();
        self.meter.factors(self.metrical, &mut self.support);
        self.clock.reset();
        self.plp.reset();
        self.salience.fill(V::Element::ZERO);
        self.score.fill(V::Element::ZERO);
        self.current = None;
        self.challenge = 0;
        self.frame = 0;
        self.last_beat = None;
        self.bpm = V::Element::ZERO;
        self.freq = V::Element::ZERO;
        self.advance = (V::Element::ZERO, V::Element::ZERO);
        self.previous = None;
        self.strength = V::Element::ZERO;
        self.fast = V::Element::ZERO;
        self.level = V::Element::ZERO;
        self.active.fill(V::Element::ZERO);
    }

    /// Analyzes `input` and appends the beats decided along the way to `beats`.
    pub fn process(&mut self, mut input: &[V::Element], beats: &mut impl Extend<Beat<V::Element>>) {
        while !input.is_empty() {
            let (used, odf) = self.onset.push(input);
            input = &input[used..];
            if let Some(x) = odf
                && let Some(beat) = self.step(x)
            {
                beats.extend(Some(beat));
            }
        }
    }

    /// The next PLP peak past the decision line: the predicted next beat, if the
    /// buffer has one.
    pub fn next_beat(&self) -> Option<Beat<V::Element>> {
        let n = self.plp.half_window();
        let (k, v, d) = self.plp.next_peak(n + self.lookahead)?;
        Some(self.beat_at(k as i64 - n as i64, v, d))
    }

    /// A beat `t` frames from the last analyzed one.
    fn beat_at(&self, t: i64, stability: V::Element, offset: V::Element) -> Beat<V::Element> {
        let hop = self.onset.hop();
        Beat {
            sample: self.onset.time(self.frame) as i64 + t * hop as i64,
            offset: offset * int(hop as LargeInt),
            emitted: (self.frame + 1) * hop as u64,
            bpm: self.bpm,
            stability,
        }
    }

    /// One onset frame through tempogram, tempo choice and PLP. Returns the beat on the
    /// decision line, if any.
    fn step(&mut self, x: [V::Element; GROUPS]) -> Option<Beat<V::Element>> {
        type E<V> = <V as GenericVector>::Element;
        self.frame = self.onset.frames() - 1;
        // Each group's tempogram in units of its own bound, so a group counts by how
        // periodic its onsets are, not how loud they are. Squared, so a clearly
        // periodic group outweighs several noisy ones.
        self.combined.fill(E::<V>::ZERO);
        self.tempogram.push(x);
        for g in 0..GROUPS {
            let spread = self.tempogram.spread(g);
            if spread > E::<V>::ZERO {
                accumulate_squares::<V>(E::<V>::ONE / spread, self.tempogram.magnitudes(g), &mut self.combined);
            }
        }
        // Bar-level evidence: does the onset pattern repeat after 1, 2 and 4 beats?
        if self.meter.push(x.iter().fold(E::<V>::ZERO, |a, &b| a + b)) {
            self.meter.factors(self.metrical, &mut self.support);
        }
        salience::<V>(
            self.alpha,
            self.harmonic,
            self.tempogram.bins_per_octave(),
            &self.combined,
            &self.support,
            &self.prior,
            &mut self.salience,
            &mut self.score,
        );
        self.plp.advance();

        // The prior and octave support pick the tempo peak. The tempo within it comes
        // from how fast the pulse phase turns: the coefficient at the current estimate
        // against the previous frame's (the phase vocoder's instantaneous frequency,
        // far finer than the tempogram resolves). The advances average as unit phasors
        // (a weight that varies with the pulse phase, like their magnitude, biases the
        // average). The estimate restarts at the peak's strongest bin whenever it
        // strays more than a few bins from the peak.
        let j = self.select()?;

        // Activity: onsets are spiky, so `fast` holds the last strong one, decaying 10x
        // over 0.75 s, and a frame is quiet when that falls under a tenth of its own 4 s
        // average (no real hit for about 0.75 s). Coverage is the tempogram window's
        // weight on active frames. A pause leaves a hole in the window that skews the
        // measured phase and tempo until the window moves past it, so both updates
        // below are weighted by its square.
        let total = x.iter().fold(E::<V>::ZERO, |a, &b| a + b);
        let held = self.fast * self.fast_alpha;
        self.fast = if total > held { total } else { held };
        self.level = self.level_alpha.mul_adde(self.fast - self.level, self.level);
        let n = self.active.len();
        self.active.copy_within(..n - 1, 1);
        self.active[0] = if self.fast * int(10) > self.level { E::<V>::ONE } else { E::<V>::ZERO };
        let mut coverage = E::<V>::ZERO;
        for (&w, &a) in self.tempogram.weights().iter().zip(&self.active) {
            coverage = w.mul_adde(a, coverage);
        }
        let trust = coverage * coverage;

        let bins = self.bins;
        let per_frame = E::<V>::ONE / (self.tempogram.fps() * int(60));
        let reach = int::<E<V>>(REACH as LargeInt);
        let lo = self.tempogram.bpm(int::<E<V>>(j as LargeInt) - reach) * per_frame;
        let hi = self.tempogram.bpm(int::<E<V>>(j as LargeInt) + reach) * per_frame;
        let restarted = !(self.freq >= lo && self.freq <= hi);
        if restarted {
            let k = argmax(&self.salience, j.saturating_sub(2), (j + 3).min(bins));
            self.freq = self.tempogram.bpm(int(k as LargeInt)) * per_frame;
            self.advance = (E::<V>::ZERO, E::<V>::ZERO);
            self.previous = None;
        }
        let f = self.freq;
        self.bpm = f / per_frame;
        // The groups' coefficients at the tempo, each scaled to its periodicity `s_g`
        // in phase and weighted by it again, as in the combined tempogram.
        let (mut re, mut im) = (E::<V>::ZERO, E::<V>::ZERO);
        let mut strength = E::<V>::ZERO;
        let at = self.tempogram.coefficients_at(self.bpm);
        for (g, &(cr, ci)) in at.iter().enumerate() {
            let spread = self.tempogram.spread(g);
            if spread > E::<V>::ZERO {
                let s = magnitude::<V>(cr, ci) / spread;
                let w = s / spread;
                re = cr.mul_adde(w, re);
                im = ci.mul_adde(w, im);
                if s > strength {
                    strength = s;
                }
            }
        }
        let m = magnitude::<V>(re, im);
        if m > E::<V>::ZERO {
            if let Some((pr, pi)) = self.previous {
                let (xr, xi) = (re.mul_adde(pr, im * pi), im.mul_adde(pr, -(re * pi)));
                let norm = E::<V>::ONE / magnitude::<V>(xr, xi);
                let a = self.tempo_alpha * trust;
                let (ar, ai) = (
                    a.mul_adde(xr * norm - self.advance.0, self.advance.0),
                    a.mul_adde(xi * norm - self.advance.1, self.advance.1),
                );
                self.advance = (ar, ai);
                let g = lane0(V::splat(ai).atan2(V::splat(ar)) / V::TAU);
                if g >= lo && g <= hi {
                    self.freq = g;
                }
            }
            self.previous = Some((re, im));
            self.strength = strength;
        }
        self.plp.add_kernel(f, re, im, E::<V>::ONE);

        // The clock's measurement: the pulse peaks where `2 pi f t + arg C = 0`, so the
        // beat phase now is `arg C / 2 pi` (cycles since the last beat), weighted by
        // how periodic the onsets are and by the coverage squared, so the clock coasts
        // through a pause and takes the phase back gradually after it. (Reading it off
        // the last PLP peak instead measured worse on music.)
        let ahead = int::<E<V>>(self.lookahead as LargeInt);
        let (psi, w) = if m > E::<V>::ZERO {
            let psi = lane0(V::splat(im).atan2(V::splat(re)) / V::TAU);
            let s = if strength < E::<V>::ONE { strength } else { E::<V>::ONE };
            (psi, s * trust)
        } else {
            (E::<V>::ZERO, E::<V>::ZERO)
        };
        let clock_beat = if restarted && w > E::<V>::ZERO {
            self.clock.resync(f, psi);
            None
        } else {
            self.clock.step(f, psi, w, ahead)
        };

        let n = self.plp.half_window();
        let (v, d) = match self.source {
            BeatSource::Plp => {
                let (v, d) = self.plp.peak_at(n + self.lookahead)?;
                if v < self.min_stability {
                    return None;
                }
                (v, d)
            }
            BeatSource::Clock => (self.strength, clock_beat? - ahead),
        };
        let at = self.frame + self.lookahead as u64;
        if let Some(last) = self.last_beat
            && int::<E<V>>((at - last) as LargeInt) * self.freq < half::<E<V>>()
        {
            return None;
        }
        self.last_beat = Some(at);
        Some(self.beat_at(self.lookahead as i64, v, d))
    }

    /// Updates and returns the current tempo bin: follows its local maximum, and moves
    /// to the global one when that keeps outscoring it.
    fn select(&mut self) -> Option<usize> {
        let bins = self.bins;
        let s = &self.score[..bins];
        let best = argmax(s, 0, bins);
        let Some(cur) = self.current else {
            if s[best] > V::Element::ZERO {
                self.current = Some(best);
            }
            return self.current;
        };
        let (lo, hi) = (cur.saturating_sub(2), (cur + 3).min(bins));
        let cur = argmax(s, lo, hi);
        let (lo, hi) = (cur.saturating_sub(2), (cur + 3).min(bins));
        let mut next = cur;
        if (best < lo || best >= hi) && s[best] > s[cur] * self.switch_ratio {
            if self.challenge > 0 && self.challenger.abs_diff(best) <= 2 {
                self.challenge += 1;
            } else {
                self.challenge = 1;
            }
            self.challenger = best;
            if self.challenge >= self.switch_frames {
                next = best;
                self.challenge = 0;
            }
        } else {
            self.challenge = 0;
        }
        self.current = Some(next);
        self.current
    }
}

/// Index of the largest of `s[lo..hi]` (the first on ties).
#[inline(always)]
fn argmax<E: FloatElement>(s: &[E], lo: usize, hi: usize) -> usize {
    let mut best = lo;
    for j in lo + 1..hi {
        if s[j] > s[best] {
            best = j;
        }
    }
    best
}

/// `out += (scale mag)^2`.
#[thermite::dispatch(V, outline)]
fn accumulate_squares<V: FloatVector>(scale: V::Element, mag: &[V::Element], out: &mut [V::Element]) {
    let l = V::LANES;
    let s = V::splat(scale);
    let mut j = 0;
    while j + l <= out.len() {
        let m = V::from_slice(&mag[j..]) * s;
        m.mul_adde(m, V::from_slice(&out[j..])).copy_to_slice(&mut out[j..]);
        j += l;
    }
}

/// `salience += alpha (mag - salience)`, then
/// `score_j = prior_j (salience_j + harmonic salience_{j + bpo}) support_j`.
#[thermite::dispatch(V, outline)]
#[allow(clippy::too_many_arguments)]
fn salience<V: FloatVector>(
    alpha: V::Element,
    harmonic: V::Element,
    bpo: usize,
    mag: &[V::Element],
    support: &[V::Element],
    prior: &[V::Element],
    sal: &mut [V::Element],
    score: &mut [V::Element],
) {
    let l = V::LANES;
    let (a, h) = (V::splat(alpha), V::splat(harmonic));
    // Every tempogram bin, the octave above the scored range included.
    let mut j = 0;
    while j + l <= mag.len() {
        let s = V::from_slice(&sal[j..]);
        a.mul_adde(V::from_slice(&mag[j..]) - s, s).copy_to_slice(&mut sal[j..]);
        j += l;
    }
    let mut j = 0;
    while j + l <= score.len() {
        let s = h.mul_adde(V::from_slice(&sal[j + bpo..]), V::from_slice(&sal[j..]));
        (s * V::from_slice(&prior[j..]) * V::from_slice(&support[j..])).copy_to_slice(&mut score[j..]);
        j += l;
    }
}
