//! Keys, key profiles and key scoring.

use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::fmt;

use thermite::LargeInt;
use thermite::prelude::*;

use super::KeyError;
use super::kernels::score_keys;

/// Pitch-class names, C first.
const NAMES: [&str; 12] = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"];

/// `i` as an element.
#[inline(always)]
fn int<E: FloatElement>(i: LargeInt) -> E {
    E::from_int(i)
}

/// Major or minor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Mode {
    /// Major.
    Major,
    /// Minor.
    Minor,
}

/// A musical key: a tonic pitch class (0 = C, 1 = C#, ..., 11 = B) and a mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Key {
    /// Tonic pitch class in `0..12`, C = 0.
    pub tonic: u8,
    /// Major or minor.
    pub mode: Mode,
}

impl Key {
    /// Number of keys: 12 major, then 12 minor.
    pub const COUNT: usize = 24;

    /// The key on `tonic` (taken modulo 12) in `mode`.
    #[must_use]
    pub const fn new(tonic: u8, mode: Mode) -> Self {
        Self { tonic: tonic % 12, mode }
    }

    /// Index in `0..24`: major keys by tonic, then minor keys by tonic.
    #[must_use]
    pub const fn index(self) -> usize {
        match self.mode {
            Mode::Major => self.tonic as usize,
            Mode::Minor => 12 + self.tonic as usize,
        }
    }

    /// The key with [`index`](Self::index) `i` (taken modulo 24).
    #[must_use]
    pub const fn from_index(i: usize) -> Self {
        let i = i % Self::COUNT;
        let mode = if i < 12 { Mode::Major } else { Mode::Minor };
        Self { tonic: (i % 12) as u8, mode }
    }

    /// The relative key: A minor for C major, C major for A minor.
    #[must_use]
    pub const fn relative(self) -> Self {
        match self.mode {
            Mode::Major => Self::new(self.tonic + 9, Mode::Minor),
            Mode::Minor => Self::new(self.tonic + 3, Mode::Major),
        }
    }

    /// The parallel key: C minor for C major.
    #[must_use]
    pub const fn parallel(self) -> Self {
        match self.mode {
            Mode::Major => Self::new(self.tonic, Mode::Minor),
            Mode::Minor => Self::new(self.tonic, Mode::Major),
        }
    }

    /// The same mode `semitones` higher (lower if negative).
    #[must_use]
    pub const fn transposed(self, semitones: i32) -> Self {
        Self::new((self.tonic as i32 + semitones).rem_euclid(12) as u8, self.mode)
    }

    /// The MIREX key-estimation score of this key as an estimate of `reference`: 1 for
    /// the same key, 1/2 for the same mode a perfect fifth above or below, 3/10 for the
    /// relative key, 1/5 for the parallel key, else 0 (the weights of `mir_eval.key`
    /// with descending fifths allowed, as MIREX has used since 2017).
    #[must_use]
    pub fn mirex_score<E: FloatElement>(self, reference: Self) -> E {
        if self == reference {
            E::ONE
        } else if self.mode == reference.mode
            && (self == reference.transposed(7) || self == reference.transposed(-7))
        {
            const { E::ConstRatio::<1, 2>::VALUE }
        } else if self == reference.relative() {
            const { E::ConstRatio::<3, 10>::VALUE }
        } else if self == reference.parallel() {
            const { E::ConstRatio::<1, 5>::VALUE }
        } else {
            E::ZERO
        }
    }
}

impl fmt::Display for Key {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mode = match self.mode {
            Mode::Major => "major",
            Mode::Minor => "minor",
        };
        write!(f, "{} {}", NAMES[self.tonic as usize], mode)
    }
}

/// A key profile: how strongly each scale degree belongs to a major and to a minor key,
/// tonic first, then each semitone above it.
///
/// The detector correlates a chroma vector with each profile rotated to each of the 12
/// tonics. Only the profile's shape matters to [`Metric::Correlation`] and
/// [`Metric::Cosine`], and [`Metric::Euclidean`] normalizes it to unit sum. Build one
/// from published numbers with [`new`](Self::new), use a built-in one, or learn one
/// from recordings with known keys ([`mean_of`](Self::mean_of),
/// [`median_of`](Self::median_of)).
///
/// # Other published profiles
///
/// Faraldo derived profiles for electronic dance music from audio ("Tonality Estimation
/// in Electronic Dance Music", PhD thesis, Universitat Pompeu Fabra, 2017): `edma`, the
/// median of averaged chromagrams of 925 EDM tracks, and `braw` / `bgate`, from 600
/// Beatport tracks (`bgate` zeroes the degrees outside the mode). They are published
/// under CC BY-NC 4.0 and are not built in. Whether and how to use them is up to you.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KeyProfile<E> {
    /// Major-key weights, tonic first.
    pub major: [E; 12],
    /// Minor-key weights, tonic first.
    pub minor: [E; 12],
}

impl<E: FloatElement> KeyProfile<E> {
    /// A profile from 12 major and 12 minor weights, tonic first.
    #[must_use]
    pub const fn new(major: [E; 12], minor: [E; 12]) -> Self {
        Self { major, minor }
    }

    /// The probe-tone ratings of Krumhansl and Kessler ("Tracing the dynamic changes in
    /// perceived tonal organization in a spatial representation of musical keys",
    /// Psychological Review 89, 1982; tabulated in Krumhansl, "Cognitive Foundations of
    /// Musical Pitch", 1990, p. 30). The profile of the Krumhansl-Schmuckler algorithm.
    #[must_use]
    pub fn krumhansl_kessler() -> Self {
        Self::from_scaled(
            &[635, 223, 348, 233, 438, 409, 252, 519, 239, 366, 229, 288],
            &[633, 268, 352, 538, 260, 353, 254, 475, 398, 269, 334, 317],
            100,
        )
    }

    /// Temperley's revised profile ("What's Key for Key? The Krumhansl-Schmuckler
    /// Key-Finding Algorithm Reconsidered", Music Perception 17, 1999; "Music and
    /// Probability", 2007, Table 6.1).
    #[must_use]
    pub fn temperley() -> Self {
        Self::from_scaled(
            &[50, 20, 35, 20, 45, 40, 20, 45, 20, 35, 15, 40],
            &[50, 20, 35, 45, 20, 40, 20, 45, 35, 20, 15, 40],
            10,
        )
    }

    /// Albrecht and Shanahan's scale-degree distributions of 490 common-practice works
    /// ("The Use of Large Corpora to Train a New Type of Key-Finding Algorithm: An
    /// Improved Treatment of the Minor Mode", Music Perception 31(1), 2013, Appendix A),
    /// made for [`Metric::Euclidean`].
    #[must_use]
    pub fn albrecht_shanahan() -> Self {
        Self::from_scaled(
            &[238, 6, 111, 6, 137, 94, 16, 214, 9, 80, 8, 81],
            &[220, 6, 104, 123, 19, 103, 12, 214, 62, 22, 61, 52],
            1000,
        )
    }

    /// Weights `major / scale`, `minor / scale`.
    fn from_scaled(major: &[LargeInt; 12], minor: &[LargeInt; 12], scale: LargeInt) -> Self {
        let mut out = Self::new([E::ZERO; 12], [E::ZERO; 12]);
        let s = int::<E>(scale);
        for d in 0..12 {
            out.major[d] = int::<E>(major[d]) / s;
            out.minor[d] = int::<E>(minor[d]) / s;
        }
        out
    }

    /// The weights of `mode`.
    #[must_use]
    pub const fn mode(&self, mode: Mode) -> &[E; 12] {
        match mode {
            Mode::Major => &self.major,
            Mode::Minor => &self.minor,
        }
    }

    /// The mean of example chroma vectors, each normalized to unit sum and rotated so
    /// its key's tonic comes first, per mode. Pass a recording's mean chroma (for
    /// example [`KeyDetector::track_chroma`](super::KeyDetector::track_chroma)) with
    /// its annotated key. Examples with no positive sum are skipped. `None` if either
    /// mode has no example left.
    pub fn mean_of<'a>(examples: impl IntoIterator<Item = (&'a [E; 12], Key)>) -> Option<Self>
    where
        E: 'a,
    {
        let mut sum = [[E::ZERO; 12]; 2];
        let mut count = [0 as LargeInt; 2];
        for (chroma, key) in examples {
            let Some(r) = rotated(chroma, key.tonic) else { continue };
            let m = key.index() / 12;
            for d in 0..12 {
                sum[m][d] = sum[m][d] + r[d];
            }
            count[m] += 1;
        }
        if count[0] == 0 || count[1] == 0 {
            return None;
        }
        let mut out = Self::new(sum[0], sum[1]);
        for d in 0..12 {
            out.major[d] = out.major[d] / int(count[0]);
            out.minor[d] = out.minor[d] / int(count[1]);
        }
        Some(out)
    }

    /// Like [`mean_of`](Self::mean_of), with the per-degree median instead of the mean,
    /// as Faraldo built his EDM profiles: robust to a few mislabeled or atypical tracks.
    #[must_use]
    pub fn median_of(examples: &[([E; 12], Key)]) -> Option<Self> {
        let mut columns: [[Vec<E>; 12]; 2] = Default::default();
        for (chroma, key) in examples {
            let Some(r) = rotated(chroma, key.tonic) else { continue };
            let m = key.index() / 12;
            for d in 0..12 {
                columns[m][d].push(r[d]);
            }
        }
        if columns[0][0].is_empty() || columns[1][0].is_empty() {
            return None;
        }
        let mut out = Self::new([E::ZERO; 12], [E::ZERO; 12]);
        for d in 0..12 {
            out.major[d] = median(&mut columns[0][d]);
            out.minor[d] = median(&mut columns[1][d]);
        }
        Some(out)
    }
}

/// `chroma` normalized to unit sum and rotated so pitch class `tonic` comes first, or
/// `None` if its sum is not positive.
fn rotated<E: FloatElement>(chroma: &[E; 12], tonic: u8) -> Option<[E; 12]> {
    let mut sum = E::ZERO;
    for &c in chroma {
        sum = sum + c;
    }
    if !positive(sum) {
        return None;
    }
    let mut out = [E::ZERO; 12];
    for d in 0..12 {
        out[d] = chroma[(tonic as usize + d) % 12] / sum;
    }
    Some(out)
}

/// `x > 0`, false for NaN.
#[inline(always)]
pub(super) fn positive<E: FloatElement>(x: E) -> bool {
    x > E::ZERO
}

/// Median of a non-empty slice (mean of the middle two for an even length).
fn median<E: FloatElement>(v: &mut [E]) -> E {
    v.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) * const { E::ConstRatio::<1, 2>::VALUE }
    }
}

/// How a chroma vector is compared with a rotated key profile. Higher scores are better.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Metric {
    /// Pearson correlation, in `-1..=1` (Krumhansl-Schmuckler).
    Correlation,
    /// Cosine similarity of the raw vectors, in `0..=1` for non-negative chroma.
    Cosine,
    /// Minus the squared Euclidean distance between the chroma and the profile, both
    /// normalized to unit sum (Albrecht and Shanahan).
    Euclidean,
}

/// Scores a chroma vector against all 24 keys of a [`KeyProfile`] at once.
///
/// The rotated, normalized profiles are a 12 x 24 matrix with keys in lanes, so a
/// scoring is 12 broadcast multiply-adds per vector of keys.
#[derive(Clone, Debug)]
pub struct KeyScorer<V: FloatVector> {
    /// Row `i` (pitch class) holds every key's normalized weight for `i`, `stride` long.
    rows: Vec<V::Element>,
    /// Per-key constant added to the dot product.
    bias: Vec<V::Element>,
    stride: usize,
    metric: Metric,
}

// RULE ZERO: construction and per-frame control. The methods below do scalar element
// work (12-entry chroma) and pass `V` to the dispatched `score_keys`.
impl<V: FloatVector> KeyScorer<V> {
    /// A scorer of `profile` under `metric`.
    ///
    /// # Panics
    ///
    /// If either mode's weights do not have a positive sum, or (for
    /// [`Metric::Correlation`]) are all equal.
    #[must_use]
    pub fn new(profile: &KeyProfile<V::Element>, metric: Metric) -> Self {
        match Self::try_new(profile, metric) {
            Ok(scorer) => scorer,
            Err(e) => panic!("{e}"),
        }
    }

    /// [`Self::new`], reporting a degenerate profile instead of panicking.
    ///
    /// # Errors
    ///
    /// [`KeyError::Profile`] if either mode's weights do not have a positive sum, or
    /// (for [`Metric::Correlation`]) are all equal.
    pub fn try_new(profile: &KeyProfile<V::Element>, metric: Metric) -> Result<Self, KeyError> {
        type E<V> = <V as GenericVector>::Element;
        let stride = Key::COUNT.div_ceil(V::LANES) * V::LANES;
        const {
            assert!(
                Key::COUNT.div_ceil(V::LANES) * V::LANES <= MAX_STRIDE,
                "vector too wide for the key scorer"
            )
        };
        let mut rows = vec![E::<V>::ZERO; 12 * stride];
        let mut bias = vec![E::<V>::ZERO; stride];
        for (m, mode) in [Mode::Major, Mode::Minor].into_iter().enumerate() {
            let Some((mut p, b)) = normalized::<V>(profile.mode(mode), metric) else {
                return Err(KeyError::Profile);
            };
            if metric == Metric::Euclidean {
                // `-|c - p|^2 = 2 c.p - |p|^2 - |c|^2`: rows hold `2 p`, the bias `-|p|^2`.
                for v in &mut p {
                    *v = *v + *v;
                }
            }
            for t in 0..12 {
                let key = 12 * m + t;
                bias[key] = b;
                for i in 0..12 {
                    rows[i * stride + key] = p[(i + 12 - t) % 12];
                }
            }
        }
        Ok(Self { rows, bias, stride, metric })
    }

    /// The metric.
    #[must_use]
    pub fn metric(&self) -> Metric {
        self.metric
    }

    /// Each key's score for `chroma`, indexed by [`Key::index`]. A chroma with no
    /// positive sum (or, under correlation, a flat one) scores 0 on every key.
    #[must_use]
    pub fn scores(&self, chroma: &[V::Element; 12]) -> [V::Element; 24] {
        let mut buf = [V::Element::ZERO; MAX_STRIDE];
        self.scores_padded(chroma, &mut buf[..self.stride]);
        let mut out = [V::Element::ZERO; 24];
        out.copy_from_slice(&buf[..24]);
        out
    }

    /// Scores into `out` (`stride` long, lanes past 24 are padding).
    pub(super) fn scores_padded(&self, chroma: &[V::Element; 12], out: &mut [V::Element]) {
        type E<V> = <V as GenericVector>::Element;
        let Some((c, c2)) = normalized::<V>(chroma, self.metric) else {
            out.fill(E::<V>::ZERO);
            return;
        };
        score_keys::<V>(&c, &self.rows, &self.bias, out);
        if self.metric == Metric::Euclidean {
            // `c2` is `-|c|^2`.
            for o in &mut out[..Key::COUNT] {
                *o = *o + c2;
            }
        }
    }

    /// Padded length of a score row.
    pub(super) fn stride(&self) -> usize {
        self.stride
    }
}

/// Widest padded score row: 24 keys in vectors of up to 64 lanes.
const MAX_STRIDE: usize = 64;

/// `x` prepared for a dot product under `metric`, and the metric's additive constant:
/// centered and unit-norm with 0 (correlation), unit-norm with 0 (cosine), or unit-sum
/// with `-|x|^2` of the unit-sum vector (Euclidean). `None` if `x` has no positive sum,
/// or is flat under correlation.
#[inline(always)]
fn normalized<V: FloatVector>(x: &[V::Element; 12], metric: Metric) -> Option<([V::Element; 12], V::Element)> {
    type E<V> = <V as GenericVector>::Element;
    let mut sum = E::<V>::ZERO;
    for &v in x {
        sum = sum + v;
    }
    if !positive(sum) {
        return None;
    }
    let mut out = *x;
    match metric {
        Metric::Correlation | Metric::Cosine => {
            if metric == Metric::Correlation {
                let mean = sum / int(12);
                for v in &mut out {
                    *v = *v - mean;
                }
            }
            let mut sq = E::<V>::ZERO;
            for &v in &out {
                sq = sq + v * v;
            }
            if !positive(sq) {
                return None;
            }
            let inv = E::<V>::ONE / V::splat(sq).sqrt().extract::<0>();
            for v in &mut out {
                *v = *v * inv;
            }
            Some((out, E::<V>::ZERO))
        }
        Metric::Euclidean => {
            let mut sq = E::<V>::ZERO;
            for v in &mut out {
                *v = *v / sum;
                sq = sq + *v * *v;
            }
            Some((out, -sq))
        }
    }
}
