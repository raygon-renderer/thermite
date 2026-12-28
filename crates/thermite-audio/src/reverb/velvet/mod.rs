//! Velvet-noise reverbs: sparse random pulses instead of dense noise.
//!
//! Velvet noise (Karjalainen and Jarvelainen 2007, and Valimaki, Holm-Rasmussen, Alary and
//! Lehtonen, "Late reverberation synthesis using filtered velvet noise", Applied
//! Sciences 7(5), 2017) has one pulse of random sign per grid cell of `Td` samples:
//!
//! ```text
//! k(m) = round(m Td + r1(m) (Td - 1)),   s(m) = +-1
//! ```
//!
//! It sounds as smooth as Gaussian noise from about 2000 pulses per second, and
//! convolving with it is one multiply-add per pulse ([`SparseFir`]), so a decaying
//! velvet sequence is a cheap stand-in for a noise impulse response.
//!
//! - Sequences: [`velvet`] (with the extended form's `delta`, Valimaki and Prawda 2021),
//!   [`dark_velvet`] (rectangular pulses, Fagerstrom et al. 2022 / 2024), envelopes
//!   ([`decay`], [`onset`]), and [`velvet_reverb`] combining them.
//! - [`band`]: a 3-band noise IR as velvet: [`band::BandVelvet`].
//! - [`dark`]: [`dark::DarkVelvet`], velvet with a lowpass shaped by pulse widths.
//! - [`ivn`]: the interleaved velvet noise reverberator of Valimaki and Prawda 2021.
//! - [`fvn`]: filtered velvet noise, segments with fitted coloration filters.
//!
//! Pulse gains here are `+-sqrt(Td)`: a velvet sequence with them has the same power
//! per sample as unit-variance white noise.

use num_traits::ToPrimitive;
use thermite::const_splat;
use thermite::math::TranscendentalMath;
use thermite::prelude::*;

use thermite_dsp::conv::{SparseFir, Tap};
use thermite_dsp::math::hash1;

pub mod band;
pub mod dark;
pub mod fvn;
pub mod ivn;

/// Uniform in [0, 1) from pulse `m` of the stream `seed`, `salt` picking the value.
#[inline(always)]
fn uniform<E: FloatElement>(seed: u64, m: usize, salt: u64) -> E {
    let h = hash1(
        seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add((m as u64).wrapping_mul(4))
            .wrapping_add(salt),
    );
    E::from_ratio((h >> 40) as thermite::LargeInt, 1 << 24)
}

/// `+-1` from pulse `m` of the stream `seed`.
#[inline(always)]
fn sign<E: FloatElement>(seed: u64, m: usize) -> E {
    if hash1(seed ^ 0xA5A5_5A5A_0F0F_F0F0 ^ (m as u64).wrapping_mul(0x2545_F491_4F6C_DD1D)) & 1 == 0 {
        E::ONE
    } else {
        -E::ONE
    }
}

/// Pulses in `len` samples at grid `td`: the whole cells, `floor(len / td)`.
#[inline(always)]
pub fn pulse_count<E: FloatElement + ToPrimitive>(td: E, len: usize) -> usize {
    E::floor(E::from_int(len as thermite::LargeInt) / td)
        .to_usize()
        .expect("finite count")
}

/// Writes velvet noise of grid `td` samples over `len` samples into `out` (at most
/// [`pulse_count`] pulses, returning how many): pulse `m` at `round(m td + r (delta td -
/// 1))`, `r` uniform in [0, 1), so it lies in the first `delta` of its cell (`delta = 1`
/// is plain velvet noise, `delta < 1` the extended form EVN). Gains `+-sqrt(td)`.
///
/// # Panics
///
/// If `td < 1` or `delta` is not in (0, 1].
#[inline(always)]
pub fn velvet<E: FloatElement + ToPrimitive>(td: E, len: usize, delta: E, seed: u64, out: &mut [Tap<E>]) -> usize {
    assert!(
        td >= E::ONE && delta > E::ZERO && delta <= E::ONE,
        "td >= 1 and 0 < delta <= 1"
    );
    let count = pulse_count(td, len).min(out.len());
    let spread = if delta * td > E::ONE {
        delta * td - E::ONE
    } else {
        E::ZERO
    };
    let gain = E::sqrt(td);
    let half = const { E::ConstRatio::<1, 2>::VALUE };
    for m in 0..count {
        let k = E::floor(E::from_int(m as thermite::LargeInt) * td + uniform::<E>(seed, m, 0) * spread + half);
        out[m] = Tap {
            delay: k.to_u32().expect("delay fits u32"),
            gain: gain * sign::<E>(seed, m),
        };
    }
    count
}

/// Writes dark velvet noise into `out` (returns the pulse count, at most [`pulse_count`]):
/// pulse `m` is a rectangle of width `widths[j]` (`j` uniform), starting at `floor(m td +
/// r (td - w))` so it ends inside its cell, with height `+-sqrt(td / w)` (the same
/// energy per cell as [`velvet`]). Each entry is `(j, tap)`: the tap belongs to the input
/// box-filtered over `widths[j]` samples ([`dark::DarkVelvet`]).
///
/// # Panics
///
/// If `widths` is empty or holds a width of zero or above `td`.
#[inline(always)]
pub fn dark_velvet<E: FloatElement + ToPrimitive>(
    td: E,
    len: usize,
    widths: &[u32],
    seed: u64,
    out: &mut [(usize, Tap<E>)],
) -> usize {
    assert!(!widths.is_empty(), "need a pulse width");
    for &w in widths {
        assert!(
            w >= 1 && E::from_int(w as thermite::LargeInt) <= td,
            "widths in 1 ..= td"
        );
    }
    let count = pulse_count(td, len).min(out.len());
    for m in 0..count {
        let j = (uniform::<E>(seed, m, 2) * E::from_int(widths.len() as thermite::LargeInt))
            .to_usize()
            .expect("index")
            .min(widths.len() - 1);
        let w = E::from_int(widths[j] as thermite::LargeInt);
        let k = E::floor(E::from_int(m as thermite::LargeInt) * td + uniform::<E>(seed, m, 0) * (td - w));
        out[m] = (
            j,
            Tap {
                delay: k.to_u32().expect("delay fits u32"),
                gain: E::sqrt(td / w) * sign::<E>(seed, m),
            },
        );
    }
    count
}

/// Delays of taps `i .. i + n` (`n <= LANES`) as a vector, zero past `n`.
#[inline(always)]
fn delays<V: FloatVector>(taps: &[Tap<V::Element>], i: usize, n: usize) -> V {
    let mut d = V::ZERO;
    for j in 0..n {
        d = d.insertv(j, V::Element::from_int(taps[i + j].delay as thermite::LargeInt));
    }
    d
}

/// Multiplies the gains of taps `i .. i + n` by the lanes of `g`.
#[inline(always)]
fn scale<V: FloatVector>(taps: &mut [Tap<V::Element>], i: usize, n: usize, g: V) {
    for j in 0..n {
        taps[i + j].gain = taps[i + j].gain * g.extractv(j);
    }
}

/// Exponential decay: gain times `10^(-3 delay / (fs rt))`, 60 dB down at `rt` seconds.
#[inline(always)]
pub fn decay<V: TranscendentalMath>(taps: &mut [Tap<V::Element>], sample_rate: u32, rt: V::Element) {
    let fs = V::splat(V::Element::from_int(sample_rate as thermite::LargeInt));
    let three: V = const_splat!(int <V::Element>: 3);
    // The limit keeps `rate * delay` finite for an `rt` of 0 (only delay 0 is heard).
    let limit: V = const_splat!(int <V::Element>: -1000);
    let rate = (-(three * V::LN_10) / (V::splat(rt) * fs)).max(limit);
    let mut i = 0;
    while i < taps.len() {
        let n = V::LANES.min(taps.len() - i);
        scale(taps, i, n, (rate * delays::<V>(taps, i, n)).exp());
        i += V::LANES;
    }
}

/// Onset ramp: silent before `predelay` seconds, then `1 - exp(-(t -
/// predelay) / onset)` (a step just after the predelay if `onset` is 0).
#[inline(always)]
pub fn onset<V: TranscendentalMath>(
    taps: &mut [Tap<V::Element>],
    sample_rate: u32,
    predelay: V::Element,
    onset: V::Element,
) {
    let fs = V::splat(V::Element::from_int(sample_rate as thermite::LargeInt));
    // Finite for an onset of 0, so 0 * inv is 0.
    let steepest: V = const_splat!(int <V::Element>: 1_000_000);
    let (pre, inv) = (
        V::splat(predelay) * fs,
        (V::ONE / (V::splat(onset) * fs)).min(steepest),
    );
    let mut i = 0;
    while i < taps.len() {
        let n = V::LANES.min(taps.len() - i);
        let d = delays::<V>(taps, i, n);
        scale(taps, i, n, V::ONE - (-(d - pre).max(V::ZERO) * inv).exp());
        i += V::LANES;
    }
}

/// Settings of a decaying velvet sequence (one channel, so vary `seed` per channel).
#[derive(Debug, Clone, Copy)]
pub struct VelvetParams<E> {
    /// Pulses per second (about 2000 or more sounds smooth unfiltered).
    pub density: E,
    /// 60 dB decay time in seconds.
    pub rt: E,
    /// Length in seconds.
    pub seconds: E,
    /// Silence before the response in seconds (as [`NoiseIr`](super::ir::NoiseIr)).
    pub predelay: E,
    /// Fade-in time constant after the predelay, in seconds.
    pub onset: E,
    /// Seed of the pulse positions and signs.
    pub seed: u64,
}

impl<E: FloatElement> VelvetParams<E> {
    /// 2400 pulses per second (grid 20 at 48 kHz), 10 ms predelay and 20 ms onset,
    /// decaying in `rt` seconds over `1.5 rt + predelay` (90 dB down).
    #[inline(always)]
    pub fn new(rt: E) -> Self {
        let predelay = const { E::ConstRatio::<1, 100>::VALUE };
        Self {
            density: const { E::ConstInt::<2400>::VALUE },
            rt,
            seconds: predelay + rt * const { E::ConstRatio::<3, 2>::VALUE },
            predelay,
            onset: const { E::ConstRatio::<2, 100>::VALUE },
            seed: 0,
        }
    }
}

/// Writes the decaying sequence of `params` at `sample_rate` into `out` (returns the
/// count): velvet noise times the exponential decay and the onset ramp.
#[inline(always)]
pub fn velvet_reverb<V: TranscendentalMath>(
    params: &VelvetParams<V::Element>,
    sample_rate: u32,
    out: &mut [Tap<V::Element>],
) -> usize
where
    V::Element: ToPrimitive,
{
    let fs = V::Element::from_int(sample_rate as thermite::LargeInt);
    let len = (params.seconds * fs).to_usize().expect("finite length");
    let n = velvet(fs / params.density, len, V::Element::ONE, params.seed, out);
    decay::<V>(&mut out[..n], sample_rate, params.rt);
    onset::<V>(&mut out[..n], sample_rate, params.predelay, params.onset);
    n
}

/// A velvet reverb: one decaying sequence per output, all from one input.
pub type VelvetReverb<V, T, const C: usize> = SparseFir<V, T, 1, C>;
