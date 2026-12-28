//! Microtuning: Scala scale (`.scl`) and keyboard mapping (`.kbm`) files, and a
//! per-note frequency table for lane-parallel pitch lookup.
//!
//! The formats are Manuel Op de Coul's Scala formats
//! (<https://www.huygens-fokker.org/scala/scl_format.html>, and the keyboard-mapping
//! section of the Scala help). A [`Scale`] lists pitches in cents or ratios above an
//! implicit 1/1, the last being the period. A [`KeyboardMap`] places scale degrees on
//! MIDI keys and anchors one key to a frequency. [`Tuning`] combines them into a table of
//! the 128 keys' frequencies, and [`Tuning::hz_p`] reads it per lane, fractional notes
//! (pitch bend) interpolated in pitch. Everything is computed in the lane element type
//! `E` (`f32` or `f64`).

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;
use core::str::FromStr;

use num_traits::NumCast;
use thermite::element::{FloatElement, FloatElementWithBits};
use thermite::math::policy::{DefaultPolicy, Policy};
use thermite::math::{ScalarMath, TranscendentalMathWithPolicy};
use thermite::prelude::*;

/// What went wrong reading a tuning file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TuningError {
    /// The file ended before a required line.
    Truncated(&'static str),
    /// A line could not be read as the value it should hold.
    Invalid {
        /// Which value.
        what: &'static str,
        /// The offending line, trimmed.
        line: String,
    },
    /// A mapping refers to a degree past the scale, or the anchor key is unmapped.
    Mapping(&'static str),
}

impl fmt::Display for TuningError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TuningError::Truncated(what) => write!(f, "file ends before the {what}"),
            TuningError::Invalid { what, line } => write!(f, "invalid {what}: {line:?}"),
            TuningError::Mapping(why) => write!(f, "bad keyboard mapping: {why}"),
        }
    }
}

/// Lines of a Scala file that are neither comments (`!`) nor, when `skip_blank`, empty.
struct Lines<'a> {
    inner: core::str::Lines<'a>,
    skip_blank: bool,
}

#[thermite::no_panic_all]
impl<'a> Lines<'a> {
    fn new(text: &'a str, skip_blank: bool) -> Self {
        Self {
            inner: text.lines(),
            skip_blank,
        }
    }

    /// The next content line, or `Truncated(what)`.
    fn next_line(&mut self, what: &'static str) -> Result<&'a str, TuningError> {
        for line in self.inner.by_ref() {
            let t = line.trim_start();
            if t.starts_with('!') || (self.skip_blank && t.is_empty()) {
                continue;
            }
            return Ok(line);
        }
        Err(TuningError::Truncated(what))
    }

    /// The first token of the next content line parsed as `T`.
    #[may_panic]
    fn next_value<T: FromStr>(&mut self, what: &'static str) -> Result<T, TuningError> {
        let line = self.next_line(what)?;
        token(line).parse::<T>().map_err(|_| invalid(what, line))
    }
}

fn invalid(what: &'static str, line: &str) -> TuningError {
    TuningError::Invalid {
        what,
        line: String::from(line.trim()),
    }
}

/// The first whitespace-separated token of a line.
#[thermite::no_panic]
fn token(line: &str) -> &str {
    line.split_whitespace().next().unwrap_or("")
}

#[thermite::no_panic]
fn int<E: FloatElement>(n: i64) -> E {
    E::from_int(n as thermite::LargeInt)
}

/// One pitch line: cents if it contains a period, else a ratio `n/d` or an integer `n`.
fn parse_pitch<E: FloatElement + ScalarMath + FromStr>(line: &str) -> Result<E, TuningError> {
    let t = token(line);
    if t.contains('.') {
        return t.parse::<E>().map_err(|_| invalid("pitch", line));
    }
    let (n, d) = match t.split_once('/') {
        Some((n, d)) => (n.parse::<i64>(), d.parse::<i64>()),
        None => (t.parse::<i64>(), Ok(1)),
    };
    let (Ok(n), Ok(d)) = (n, d) else {
        return Err(invalid("pitch", line));
    };
    if n <= 0 || d <= 0 {
        return Err(invalid("pitch", line));
    }
    // Cents of n/d: 1200 (log2 n - log2 d), each log exact for powers of two.
    Ok(int::<E>(1200) * (large_int::<E>(n).scalar_log2() - large_int::<E>(d).scalar_log2()))
}

/// Any `n >= 0` as a float, rounded when `E` cannot hold it: summed from 20-bit digits,
/// each exact.
#[thermite::no_panic]
fn large_int<E: FloatElement>(n: i64) -> E {
    let mut x = E::ZERO;
    let mut shift = 60;
    while shift >= 0 {
        x = x * int::<E>(1 << 20) + int::<E>((n >> shift) & 0xF_FFFF);
        shift -= 20;
    }
    x
}

/// A Scala scale: pitches in cents above the implicit unison, the last one the period
/// (usually the octave, 1200 cents).
#[derive(Debug, Clone, PartialEq)]
pub struct Scale<E> {
    /// The description line.
    pub description: String,
    /// Degrees 1...N in cents, the last being the period.
    pub cents: Vec<E>,
}

#[thermite::no_panic_all]
impl<E: FloatElement + ScalarMath + FromStr> Scale<E> {
    /// Reads a `.scl` file: comment lines start with `!`. The first other line is the
    /// description, the next the number of notes `N`, then `N` pitches, each in cents
    /// when it contains a period (`701.955`) and a ratio otherwise (`3/2`, or `2` for
    /// `2/1`). Text after a pitch is ignored.
    ///
    /// # Errors
    ///
    /// When a line is missing or unreadable, or `N` is 0.
    #[may_panic]
    pub fn parse_scl(text: &str) -> Result<Self, TuningError> {
        let mut lines = Lines::new(text, false);
        let description = String::from(lines.next_line("description")?.trim());
        let count_line = lines.next_line("note count")?;
        let count = token(count_line).parse::<usize>().map_err(|_| invalid("note count", count_line))?;
        if count == 0 {
            return Err(invalid("note count", count_line));
        }
        // Not reserved from `count`, which the file may claim to be anything.
        let mut cents = Vec::new();
        for _ in 0..count {
            cents.push(parse_pitch(lines.next_line("pitches")?)?);
        }
        Ok(Self { description, cents })
    }

    /// `n`-tone equal temperament of the octave (`n >= 1`).
    #[may_panic]
    pub fn equal(n: usize) -> Self {
        let mut cents = Vec::with_capacity(n);
        for i in 1..=n {
            cents.push(int::<E>(1200 * i as i64) / int::<E>(n as i64));
        }
        Self {
            description: String::from("equal temperament"),
            cents,
        }
    }

    /// Cents of degree `d` (any integer): whole periods plus the degree within one.
    ///
    /// # Panics
    ///
    /// If [`cents`](Self::cents) is empty.
    #[may_panic]
    pub fn degree_cents(&self, d: i64) -> E {
        let n = self.cents.len() as i64;
        let (period, r) = (d.div_euclid(n), d.rem_euclid(n));
        let base = if r == 0 { E::ZERO } else { self.cents[r as usize - 1] };
        int::<E>(period) * self.cents[n as usize - 1] + base
    }
}

/// Largest keyboard map read from a file.
const MAX_MAP: i64 = 1 << 16;

/// Whether `key` is close enough to the MIDI range that key arithmetic cannot overflow and
/// its cents are exact in `f32`.
#[thermite::no_panic]
fn key_in_range(key: i64) -> bool {
    key >= -32768 && key <= 32768
}

/// A Scala keyboard mapping: which scale degree each MIDI key plays, and the anchor.
#[derive(Debug, Clone, PartialEq)]
pub struct KeyboardMap<E> {
    /// First key retuned.
    pub first: u8,
    /// Last key retuned.
    pub last: u8,
    /// The key that plays degree 0 (the first map entry).
    pub middle: i64,
    /// The key whose frequency is given.
    pub reference: i64,
    /// Frequency of the reference key, Hz.
    pub reference_hz: E,
    /// The degree that counts as the map's period (0 = the scale's period).
    pub octave_degree: usize,
    /// Degree per key in the repeating pattern, `None` for unmapped keys, empty for a
    /// linear mapping (key `middle + d` plays degree `d`).
    pub map: Vec<Option<usize>>,
}

#[thermite::no_panic_all]
impl<E: FloatElement + ScalarMath + FromStr> KeyboardMap<E> {
    /// Linear mapping with `middle` playing degree 0 and `reference` sounding at
    /// `reference_hz`: Scala's default is middle 60, reference 69 at 440 Hz.
    #[may_panic]
    pub fn linear(middle: i64, reference: i64, reference_hz: E) -> Self {
        Self {
            first: 0,
            last: 127,
            middle,
            reference,
            reference_hz,
            octave_degree: 0,
            map: Vec::new(),
        }
    }

    /// Reads a `.kbm` file: map size, first key, last key, middle key, reference key,
    /// reference frequency, octave degree, then one degree per map entry (`x` for an
    /// unmapped key), each on its own line, `!` comments allowed. Entries missing at the
    /// end of the file are unmapped.
    ///
    /// # Errors
    ///
    /// When a line before the map is missing, a line is unreadable, or the map size,
    /// middle key or reference key is out of range (above 65536, or 32768 from 0).
    #[may_panic]
    pub fn parse_kbm(text: &str) -> Result<Self, TuningError> {
        let mut lines = Lines::new(text, true);
        let size = lines.next_value::<i64>("map size")?;
        let first = lines.next_value::<i64>("first key")?;
        let last = lines.next_value::<i64>("last key")?;
        let middle = lines.next_value::<i64>("middle key")?;
        let reference = lines.next_value::<i64>("reference key")?;
        let reference_hz = lines.next_value::<E>("reference frequency")?;
        let octave_degree = lines.next_value::<i64>("octave degree")?;
        if size > MAX_MAP {
            return Err(TuningError::Mapping("map size out of range"));
        }
        if !key_in_range(middle) || !key_in_range(reference) {
            return Err(TuningError::Mapping("middle or reference key out of range"));
        }
        let size = size.max(0) as usize;
        let mut map = Vec::new();
        while map.len() < size {
            let Ok(line) = lines.next_line("map entries") else {
                map.resize(size, None);
                break;
            };
            let t = token(line);
            if t.eq_ignore_ascii_case("x") {
                map.push(None);
            } else {
                let d = t.parse::<i64>().map_err(|_| invalid("map entry", line))?;
                map.push(if d < 0 { None } else { Some(d as usize) });
            }
        }
        Ok(Self {
            first: first.clamp(0, 127) as u8,
            last: last.clamp(0, 127) as u8,
            middle,
            reference,
            reference_hz,
            octave_degree: octave_degree.max(0) as usize,
            map,
        })
    }

    /// Cents of `key` relative to the middle key's degree 0, or `None` if unmapped.
    #[may_panic]
    fn key_cents(&self, scale: &Scale<E>, key: i64) -> Result<Option<E>, TuningError> {
        let d = key - self.middle;
        if self.map.is_empty() {
            return Ok(Some(scale.degree_cents(d)));
        }
        let m = self.map.len() as i64;
        let (round, j) = (d.div_euclid(m), d.rem_euclid(m) as usize);
        let Some(e) = self.map[j] else {
            return Ok(None);
        };
        if e > scale.cents.len() || self.octave_degree > scale.cents.len() {
            return Err(TuningError::Mapping("degree past the end of the scale"));
        }
        let period = if self.octave_degree == 0 {
            scale.cents[scale.cents.len() - 1]
        } else {
            scale.cents[self.octave_degree - 1]
        };
        let base = if e == 0 { E::ZERO } else { scale.cents[e - 1] };
        Ok(Some(int::<E>(round) * period + base))
    }
}

/// Base-2 logarithms of the 128 MIDI keys' frequencies under a scale and keyboard
/// mapping.
#[derive(Debug, Clone, PartialEq)]
pub struct Tuning<E> {
    log2: [E; 128],
}

#[thermite::no_panic_all]
impl<E: FloatElement + ScalarMath + FromStr> Tuning<E> {
    /// Combines `scale` and `map`: key `k` sounds at `$f_\text{ref} \cdot 2^{(c(k) -
    /// c(\text{ref})) / 1200}$`, `c` the mapped cents. Keys outside `first...last` and
    /// unmapped keys follow 12-tone equal temperament from the reference.
    ///
    /// # Errors
    ///
    /// When the reference key is unmapped, the map names a degree past the scale, the
    /// scale is empty, the reference frequency is not positive and finite, or the middle
    /// or reference key is more than 32768 from 0.
    #[may_panic]
    pub fn new(scale: &Scale<E>, map: &KeyboardMap<E>) -> Result<Self, TuningError> {
        if scale.cents.is_empty() {
            return Err(TuningError::Mapping("the scale has no degrees"));
        }
        if !key_in_range(map.middle) || !key_in_range(map.reference) {
            return Err(TuningError::Mapping("middle or reference key out of range"));
        }
        let hz = map.reference_hz;
        // `hz - hz` is 0 only when finite.
        if !(hz > E::ZERO && hz - hz == E::ZERO) {
            return Err(TuningError::Mapping("the reference frequency is not positive and finite"));
        }
        let ref_cents = map
            .key_cents(scale, map.reference)?
            .ok_or(TuningError::Mapping("the reference key is unmapped"))?;
        let ref_log2 = map.reference_hz.scalar_log2();
        let per_cent = E::ONE / int::<E>(1200);
        let mut log2 = [E::ZERO; 128];
        for k in 0..128i64 {
            let in_range = k >= map.first as i64 && k <= map.last as i64;
            let cents = match (in_range, map.key_cents(scale, k)?) {
                (true, Some(c)) => c - ref_cents,
                _ => int::<E>(100 * (k - map.reference)),
            };
            log2[k as usize] = ref_log2 + cents * per_cent;
        }
        Ok(Self { log2 })
    }

    /// 12-tone equal temperament, A4 (key 69) at `a4` Hz.
    ///
    /// # Panics
    ///
    /// If `a4` is not positive and finite.
    #[may_panic]
    pub fn equal(a4: E) -> Self {
        Self::new(&Scale::equal(12), &KeyboardMap::linear(60, 69, a4)).expect("a linear map is valid for a positive finite pitch")
    }

    /// Frequency of `key`, Hz.
    pub fn key_hz(&self, key: u8) -> E {
        self.log2[key.min(127) as usize].scalar_exp2()
    }

    /// The base-2 logarithm of every key's frequency.
    pub fn log2_table(&self) -> &[E; 128] {
        &self.log2
    }
}

#[thermite::no_panic_all]
impl<E: FloatElementWithBits> Tuning<E> {
    /// Frequency per lane of a fractional key `note` (0...127, clamped): linear
    /// interpolation of `log2 f` between the neighbouring keys, so a bend of half a key
    /// lands halfway in pitch between their (possibly unequal) steps.
    #[inline(always)]
    pub fn hz_p<V, P: Policy>(&self, note: V) -> V
    where
        V: FloatVectorWithBits<Element = E> + TranscendentalMathWithPolicy,
        <V::Bits as GenericVector>::Element: NumCast,
        V::Bits: VectorIndices<V>,
    {
        let top = V::splat(int::<E>(127));
        let n = note.max(V::ZERO).min(top);
        let lo = n.floor().min(top - V::ONE);
        // Whatever `max` / `min` do with a NaN note (by backend: NaN or a clamp), a NaN
        // here fails both compares and reads key 0.
        let lo = (lo.cmp_ge(V::ZERO) & lo.cmp_le(top - V::ONE)).select(lo, V::ZERO);
        let i = lo.cast::<V::Bits>();
        let p = self.log2.as_ptr();
        // SAFETY: every lane of `i` is in 0..=126, so `i` and `i + 1` index the 128 keys.
        let (a, b) = unsafe {
            (
                <V::Bits as VectorIndices<V>>::gather_ptr(p, i),
                <V::Bits as VectorIndices<V>>::gather_ptr(p.add(1), i),
            )
        };
        (n - lo).mix(a, b).exp2_p::<P>()
    }

    /// [`hz_p`](Self::hz_p) under the default policy.
    #[inline(always)]
    pub fn hz<V>(&self, note: V) -> V
    where
        V: FloatVectorWithBits<Element = E> + TranscendentalMathWithPolicy,
        <V::Bits as GenericVector>::Element: NumCast,
        V::Bits: VectorIndices<V>,
    {
        self.hz_p::<V, DefaultPolicy>(note)
    }
}
