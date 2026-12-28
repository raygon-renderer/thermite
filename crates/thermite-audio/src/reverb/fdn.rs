//! Feedback delay network reverb: parallel feedback combs, mixed through a Hadamard
//! matrix, with per-band decay times.
//!
//! `N = K * LANES` delay lines, **one line per lane**: every line has its own length and
//! its own absorption filter, so per-line recursions stay lane-parallel. The delay
//! memory is one ring of rows of `N` elements in a caller's slice: each sample writes a
//! row (`K` contiguous stores) and reads each line `m_i` rows back (`K` gathers, or `4K`
//! with modulation).
//!
//! Per sample (Jot and Chaigne 1991):
//!
//! ```text
//! s_i = line_i delayed m_i            (fractional and moving with modulation)
//! a_i = A_i(z) s_i                    (absorption: gain and two first-order shelves)
//! line_i <- (H a)_i / sqrt(N) + b_i x (H: Sylvester Hadamard, b: random +-1 / sqrt(N))
//! ```
//!
//! The outputs are the absorbed line signals `a`: `N` mutually decorrelated channels
//! (with 16 lines, a 3rd-order ambisonic diffuse tail after
//! [`apply_sn3d_diffuse`](super::ir::apply_sn3d_diffuse)'s gains), or stereo from two
//! orthogonal Hadamard rows.
//!
//! Each line's absorption is set from its length so every line decays at the same rate
//! per band (the fix for the "metallic" spread of non-proportional damping): band gains
//! `$g_b = 10^{-3 m_i / (f_s T_{60,b})}$`, realized as `g_mid` times a first-order low shelf
//! (DC gain `g_lo / g_mid`) and high shelf (Nyquist gain `g_hi / g_mid`), each with
//! half its dB change at its crossover. The decay times are exact at DC and Nyquist and
//! approximate in the middle band, where both shelves' skirts reach.
//! [`Fdn::set_octave_decay`] instead takes ten octave-band decay times and adds an octave
//! graphic EQ per line (the two-stage filter of [`geq`](super::geq)).
//!
//! # Decay times: T60, T30 and which setter to use
//!
//! A decay time (T60, the reverberation time) is how long sound takes to fall 60 dB
//! after the source stops. Rooms decay at different rates per frequency (bass usually
//! lingers, treble dies sooner), so they are described by one time per octave band.
//!
//! Room measurements report T30 (ISO 3382-1): the impulse response is filtered to one
//! octave, Schroeder's backward-integrated energy curve is taken, a line is fitted to
//! its -5...-35 dB span and extended to -60 dB. The -5 dB start skips the direct sound, and
//! stopping at -35 dB stays above the noise floor. T20 does the same over -5...-25 dB.
//!
//! An octave band holds a range of decay rates, and that fit leans toward the slowest
//! of them, so a band's T30 is not the decay at its centre frequency:
//! - [`Fdn::set_octave_decay`] makes each band's centre decay at the given time. Use it
//!   for values chosen by ear or from a model.
//! - [`Fdn::set_octave_t30`] takes the times as measured octave T30s (room data,
//!   published specifications) and pre-compensates so the network's own octave T30s
//!   match. Feeding such data to `set_octave_decay` instead reads several percent long
//!   wherever neighbouring bands differ.
//!
//! [`analysis`](super::analysis) measures all of these on a rendered impulse response.
//!
//! Options around the loop, none changing it:
//! - a feedforward diffuser ([`FdnParams::diffusion`]): stages of per-line delays, sign
//!   flips and the normalized Hadamard in front of the lines, `N` times more echoes per
//!   stage from the first pass on.
//! - frequency-dependent stereo coherence ([`process_stereo_coherent`]): the two output
//!   rows through a [`CoherenceMix`].
//!
//! Options inside the loop:
//! - in-loop allpasses ([`FdnParams::loop_allpass`]): stages of allpass sections on
//!   each line between its delay and its absorption, so every pass through the loop
//!   multiplies the echoes again and the density keeps building (Dattorro 1997, Dahl and
//!   Jot, "A reverberator based on absorbent all-pass filters", DAFx-00, and Schlecht,
//!   "Allpass feedback delay networks", IEEE TSP 69, 2021). Each section is the
//!   orthogonal two-port of Bilbao (IEEE SPL 2005) and Werner (DAFx-20),
//!   `$y = g x + s w$`, `$u = s x - g w$`, `$s = \sqrt{1 - g^2}$`, `w` the section's
//!   delay output and `u` its input: the transfer function is `$(g + z^{-M}) / (1 + g
//!   z^{-M})$`, and the section stays lossless even when `g` changes every sample,
//!   which a Schroeder allpass does not. Each section's delay also loses the mid-band
//!   decay of its length (Dahl and Jot's absorbent allpass), and the line's absorption
//!   is designed for the line plus its allpasses less that loss: the mid-band decay per
//!   second is then exact however long a frequency lingers in the allpasses, and `g`
//!   sets the diffusion, not the decay.
//! - allpass-coefficient modulation ([`FdnParams::loop_allpass_depth`]): `g` moves per
//!   line on a slow LFO, smearing the modes without the pitch wobble of delay
//!   modulation, losslessly (above).
//! - decay-time jitter ([`FdnParams::decay_jitter`]): each line's mid-band decay time
//!   moves within `$T (1 \pm d)$` on its own LFO. Every loop gain stays below 1 for any
//!   trajectory (`$T > 0$`), and with an orthogonal mix the energy then cannot grow, so
//!   the network stays stable. The lines briefly decay unevenly.
//!
//! Line writes and filter states are flushed under the policy's denormal behavior, so
//! a decaying tail does not slow down on x86 (see [`crate::policy`]).

use num_traits::{NumCast, ToPrimitive};
use thermite::const_splat;
use thermite::math::policy::Policy;
use thermite::math::{ScalarMath, TranscendentalMath};
use thermite::prelude::*;

use thermite_dsp::math::{flush, hash1, int, spline};
use crate::policy::DefaultAudioPolicy;
use crate::reverb::coherence::CoherenceMix;
use crate::reverb::geq::{
    Biquad, CURVE_POINTS, active_bands, curve_frequencies, octave_absorption, octave_t30, power_db, section_power,
};
pub use crate::reverb::geq::{OCTAVE_BANDS, octave_centers};
use crate::reverb::fdn_layout::FdnLayout;
use crate::reverb::{Section, absorption, nearest_prime, next_prime};

/// Samples between modulation updates. At the presets' depth and rate a delay moves
/// about 0.03 samples per update.
const MOD_BLOCK: usize = 32;

/// Most lane-butterfly stages a vector needs (64 lanes).
const MAX_STAGES: usize = 6;

/// The in-register half of a Sylvester Hadamard transform: butterflies across lanes
/// `j` and `j ^ s` for `s = 1, 2, 4, ...`, each a lane permute and one FMA.
#[derive(Debug, Clone, Copy)]
pub struct Hadamard<V: GenericVector> {
    perm: [V::Unsigned; MAX_STAGES],
    sign: [V; MAX_STAGES],
}

#[thermite::no_panic_all]
impl<V: FloatVector> Hadamard<V>
where
    <V::Unsigned as GenericVector>::Element: NumCast,
{
    /// The butterfly stages for `V::LANES` lanes.
    #[inline(always)]
    pub fn new() -> Self {
        let mut perm = [V::Unsigned::splat(int(0)); MAX_STAGES];
        let mut sign = [V::ONE; MAX_STAGES];
        let mut stage = 0;
        let mut s = 1;
        while s < V::LANES {
            for j in 0..V::LANES {
                perm[stage] = perm[stage].insertv(j, int((j ^ s) as u32));
                if j & s != 0 {
                    sign[stage] = sign[stage].insertv(j, -V::Element::ONE);
                }
            }
            stage += 1;
            s *= 2;
        }
        Self { perm, sign }
    }

    /// `x <- H x` (unnormalized, entries `+-1`) over the `K * LANES` values in `x`, value
    /// `k * LANES + j` in lane `j` of `x[k]`: `(H x)_i = sum_j (-1)^popcount(i & j) x_j`.
    ///
    /// # Panics
    ///
    /// If `K` is not a power of two.
    #[inline(always)]
    #[may_panic]
    pub fn apply<const K: usize>(&self, x: &mut [V; K]) {
        assert!(K.is_power_of_two(), "Hadamard size must be a power of two");
        let mut h = 1;
        while h < K {
            let mut i = 0;
            while i < K {
                for j in i..i + h {
                    let (a, b) = (x[j], x[j + h]);
                    x[j] = a + b;
                    x[j + h] = a - b;
                }
                i += 2 * h;
            }
            h *= 2;
        }
        let mut stage = 0;
        let mut s = 1;
        while s < V::LANES {
            for k in 0..K {
                x[k] = self.sign[stage].mul_adde(x[k], x[k].permutev(self.perm[stage]));
            }
            stage += 1;
            s *= 2;
        }
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> Default for Hadamard<V>
where
    <V::Unsigned as GenericVector>::Element: NumCast,
{
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

/// Settings of an [`Fdn`].
#[derive(Debug, Clone, Copy)]
pub struct FdnParams<E> {
    /// Low, mid and high bands' 60 dB decay times in seconds.
    pub rt: [E; 3],
    /// Low / mid and mid / high crossover frequencies in Hz.
    pub xover: [E; 2],
    /// Shortest and longest line delay in seconds. Lengths spread geometrically between.
    pub delay: [E; 2],
    /// Peak delay modulation in samples (0 turns modulation off: one gather per line).
    pub depth: E,
    /// Modulation rate in Hz (each line slightly different).
    pub rate: E,
    /// Seeds the delay-length jitter, input signs, modulation phases and diffuser.
    pub seed: u64,
    /// Feedforward diffuser stages in front of the lines (0 to [`MAX_DIFFUSION`], 0 = off).
    pub diffusion: usize,
    /// Span of the longest diffuser stage in seconds. Each earlier stage spans half the
    /// next.
    pub diffusion_time: E,
    /// Allpass stages inside each line's loop (0 to [`MAX_LOOP_ALLPASS`], 0 = off).
    pub loop_allpass: usize,
    /// Span of the longest in-loop allpass stage in seconds. Each earlier stage spans
    /// half the next, and a line's section lies in the upper half of its stage's span.
    pub loop_allpass_time: E,
    /// In-loop allpass coefficient `g` (`|g| < 1`): how much each pass diffuses.
    pub loop_allpass_gain: E,
    /// Peak change of `g` by modulation (0 = fixed). `|g|` is clamped to 0.95.
    pub loop_allpass_depth: E,
    /// Allpass coefficient modulation rate in Hz (each line slightly different).
    pub loop_allpass_rate: E,
    /// Relative decay-time jitter `d` (0 = off, below 1): each line's mid-band decay
    /// time moves within `T (1 +- d)`.
    pub decay_jitter: E,
    /// Decay-time jitter rate in Hz (each line slightly different).
    pub jitter_rate: E,
}

/// Most feedforward diffuser stages.
pub const MAX_DIFFUSION: usize = 4;

/// Most in-loop allpass stages per line.
pub const MAX_LOOP_ALLPASS: usize = 4;


#[thermite::no_panic_all]
impl<E: FloatElement> FdnParams<E> {
    /// A short, dry space: band decay times 0.1 / 0.3 / 0.35 s (crossovers 500 Hz and 4
    /// kHz) on short lines (6 to 18 ms: dense echoes within a few ms), unmodulated, no
    /// diffuser.
    #[inline(always)]
    pub fn short() -> Self {
        let r = |n, d| E::from_ratio(n, d);
        Self {
            rt: [r(1, 10), r(3, 10), r(35, 100)],
            xover: [r(500, 1), r(4000, 1)],
            delay: [r(6, 1000), r(18, 1000)],
            depth: E::ZERO,
            rate: E::ZERO,
            seed: 0,
            diffusion: 0,
            diffusion_time: r(1, 100),
            loop_allpass: 0,
            loop_allpass_time: r(5, 1000),
            loop_allpass_gain: r(1, 2),
            loop_allpass_depth: E::ZERO,
            loop_allpass_rate: E::ZERO,
            decay_jitter: E::ZERO,
            jitter_rate: E::ZERO,
        }
    }

    /// A medium room (about 1.2 s low, 1 s mid, 0.6 s
    /// high) on 15 to 40 ms lines, with 0.3 ms of modulation at 0.5 Hz, no diffuser.
    #[inline(always)]
    pub fn room() -> Self {
        let r = |n, d| E::from_ratio(n, d);
        Self {
            rt: [r(12, 10), r(1, 1), r(6, 10)],
            xover: [r(500, 1), r(4000, 1)],
            delay: [r(15, 1000), r(40, 1000)],
            depth: r(14, 1),
            rate: r(1, 2),
            seed: 0,
            diffusion: 0,
            diffusion_time: r(2, 100),
            loop_allpass: 0,
            loop_allpass_time: r(8, 1000),
            loop_allpass_gain: r(1, 2),
            loop_allpass_depth: E::ZERO,
            loop_allpass_rate: E::ZERO,
            decay_jitter: E::ZERO,
            jitter_rate: E::ZERO,
        }
    }
}

/// Largest number of pair sums `m_i + m_j` (`i <= j`) inside any `window` samples: the
/// size of the biggest bunch of second-pass echoes. Arithmetic-looking delay sets score
/// high and buzz at `fs / spacing`.
#[thermite::no_panic]
pub fn cluster_score(delays: &[usize], window: usize) -> usize {
    let n = delays.len();
    let mut best = 0;
    for a in 0..n {
        for b in a..n {
            let lo = delays[a] + delays[b];
            let mut count = 0;
            for c in 0..n {
                for d in c..n {
                    let s = delays[c] + delays[d];
                    if s >= lo && s < lo + window {
                        count += 1;
                    }
                }
            }
            best = best.max(count);
        }
    }
    best
}

/// Fills `out` with distinct prime delay lengths between `min` and `max` samples:
/// geometric spacing, each jittered by up to a quarter step (seeded), snapped to the
/// nearest prime, or the next larger unused one if that is taken. Distinct primes are mutually prime, so no two lines share a
/// period. Of seeds `seed .. seed + 32`, keeps the set with the lowest
/// [`cluster_score`] over 1 ms windows at `sample_rate`.
#[inline(always)]
pub fn delay_lengths<V: TranscendentalMath>(min: usize, max: usize, sample_rate: u32, seed: u64, out: &mut [usize])
where
    V::Element: ToPrimitive,
{
    let n = out.len();
    assert!(n >= 2 && min >= 2 && max > min, "need two or more lines and min < max");
    let window = (sample_rate as usize / 1000).max(1);
    let e = |v: usize| V::splat(V::Element::from_int(v as thermite::LargeInt));
    // Step ratio r = (max / min)^(1 / (n - 1)) in log form.
    let log_step = (e(max) / e(min)).ln() / e(n - 1);
    let mut best = usize::MAX;
    let mut trial = [0usize; 64];
    assert!(n <= trial.len(), "at most 64 lines");
    for s in 0..32u64 {
        for k in 0..n {
            let h = hash1(seed.wrapping_add(s).wrapping_mul(64).wrapping_add(k as u64));
            // Jitter in -1/4 ... 1/4 of a step.
            let jitter = e((h >> 11) as usize % 1001) / e(1000) * V::HALF - const_splat!(ratio <V::Element>: 1 / 4);
            let m = (e(min) * ((e(k) + jitter) * log_step).exp()).round().extract::<0>();
            let mut p = nearest_prime(m.to_usize().expect("finite length").max(2));
            while trial[..k].contains(&p) {
                // Strictly larger every round, so the search ends.
                p = next_prime(p + 1);
            }
            trial[k] = p;
        }
        let score = cluster_score(&trial[..n], window);
        if score < best {
            best = score;
            out.copy_from_slice(&trial[..n]);
        }
    }
}

/// Gathers `buf[idx]` without bounds checks.
///
/// # Safety
///
/// Every lane of `idx` must be below `buf.len()`.
#[inline(always)]
#[thermite::no_panic]
unsafe fn read<V: FloatVectorWithBits>(buf: &[V::Element], idx: V::Bits) -> V
where
    V::Bits: VectorIndices<V>,
{
    unsafe { <V::Bits as VectorIndices<V>>::gather_ptr(buf.as_ptr(), idx) }
}

/// A feedback delay network of `K * V::LANES` lines, one per lane. See the module docs.
pub struct Fdn<V: FloatVectorWithBits, const K: usize> {
    /// The buffer's rings and write rows; the unchecked stores and gathers trust it.
    layout: FdnLayout,
    /// Nominal delay per line, in samples, as floats and as indices.
    m: [V; K],
    mi: [V::Bits; K],
    lo: [Section<V>; K],
    hi: [Section<V>; K],
    input: [V; K],
    hadamard: Hadamard<V>,
    scale: V,
    depth: V,
    phase: [V; K],
    /// Seeded starting phases, restored by `reset`.
    phase0: [V; K],
    step: [V; K],
    /// Modulated read: integer delay and cubic weights, refreshed every `MOD_BLOCK`
    /// samples, with `countdown` samples until the next refresh.
    taps: [V::Bits; K],
    weights: [[V; 4]; K],
    /// The modulated read's rows at offsets 1, 0 and -1 last sample: with the taps held,
    /// they are this sample's offsets 0, -1 and -2.
    window: [[V; 3]; K],
    countdown: usize,
    /// Octave-EQ stage of the absorption, the first `geq_bands` sections per vector (0:
    /// shelves only).
    geq: [[Biquad<V>; OCTAVE_BANDS]; K],
    geq_bands: usize,
    /// Feedforward diffuser: per-stage line delays (rows) and signs, `diff_stages` used,
    /// each a ring of `diff_rows` rows after the network's, and `di` its write row.
    diff_delay: [[V::Bits; K]; MAX_DIFFUSION],
    diff_sign: [[V; K]; MAX_DIFFUSION],
    /// Loop length the absorption is designed for: the line delay plus its allpasses.
    m_loop: [V; K],
    /// In-loop allpasses: per-stage section delays (rows), `ap_stages` used, each a ring
    /// of `ap_rows` rows after the diffuser's, and `ai` its write row.
    ap_delay: [[V::Bits; K]; MAX_LOOP_ALLPASS],
    /// Mid-band loss of each section's delay (absorbent allpass).
    ap_att: [[V; K]; MAX_LOOP_ALLPASS],
    /// Current coefficient `g` and `sqrt(1 - g^2)` per line, then base, modulation depth and
    /// LFO.
    ap_g: [V; K],
    ap_s: [V; K],
    ap_g0: V,
    ap_depth: V,
    ap_phase: [V; K],
    ap_phase0: [V; K],
    ap_step: [V; K],
    /// Decay-time jitter: depth `d`, per-line `-3 ln(10) m_loop / (fs T_mid)` (the line's
    /// log loop gain at mid-band), LFO, and the current gain factor per line.
    jit_depth: V,
    jit_log: [V; K],
    jit_phase: [V; K],
    jit_phase0: [V; K],
    jit_step: [V; K],
    jit: [V; K],
    /// Samples until the allpass coefficients and jitter gains refresh.
    slow_countdown: usize,
}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits + TranscendentalMath, const K: usize> Fdn<V, K>
where
    <V::Bits as GenericVector>::Element: NumCast,
    <V::Unsigned as GenericVector>::Element: NumCast,
{
    /// Lines in the network.
    pub const LINES: usize = K * V::LANES;

    /// A network at `sample_rate` with delay lengths from [`delay_lengths`] over
    /// `params.delay`.
    #[inline(always)]
    #[may_panic]
    pub fn new(sample_rate: u32, params: &FdnParams<V::Element>) -> Self
    where
        V::Element: ToPrimitive,
    {
        let fs = V::Element::from_int(sample_rate as thermite::LargeInt);
        let samples = |s: V::Element| (s * fs).to_usize().expect("finite delay");
        let mut delays = [0usize; 64];
        let n = Self::LINES;
        delay_lengths::<V>(
            samples(params.delay[0]),
            samples(params.delay[1]),
            sample_rate,
            params.seed,
            &mut delays[..n],
        );
        Self::with_delays(sample_rate, params, &delays[..n])
    }

    /// A network with the given line lengths in samples (`LINES` of them, each above the
    /// modulation depth plus 2).
    ///
    /// # Panics
    ///
    /// If `delays` has the wrong length, `K` is not a power of two, a delay is too
    /// short for the modulation, or the buffer would reach 2^31 elements.
    #[inline(always)]
    #[may_panic]
    pub fn with_delays(sample_rate: u32, params: &FdnParams<V::Element>, delays: &[usize]) -> Self
    where
        V::Element: ToPrimitive,
    {
        let (l, n) = (V::LANES, Self::LINES);
        assert_eq!(delays.len(), n, "one delay per line");
        assert!(K.is_power_of_two(), "the line count must be a power of two");
        let depth = params.depth.to_usize().unwrap_or(0).saturating_add(1);
        let max = delays.iter().copied().max().expect("at least one line");
        assert!(
            delays.iter().all(|&m| m > depth.saturating_add(2)),
            "delays must exceed the modulation depth"
        );

        let fs = V::splat(V::Element::from_int(sample_rate as thermite::LargeInt));
        let e = |v: usize| V::Element::from_int(v as thermite::LargeInt);
        let mut m = [V::ZERO; K];
        let mut input = [V::ZERO; K];
        let mut phase = [V::ZERO; K];
        let mut step = [V::ZERO; K];
        let inv_sqrt_n = V::ONE / V::splat(e(n)).sqrt();
        for k in 0..K {
            for j in 0..l {
                let i = k * l + j;
                let h = hash1(params.seed ^ 0x5EED_0000_0000_0000 ^ i as u64);
                let sign = |bit: bool| if bit { -V::Element::ONE } else { V::Element::ONE };
                m[k] = m[k].insertv(j, e(delays[i]));
                input[k] = input[k].insertv(j, sign(h & 1 != 0));
                // Phase in -1 ... 1, rate spread over +-10%.
                phase[k] = phase[k].insertv(j, e((h >> 8) as usize % 2000) / e(1000) - V::Element::ONE);
                step[k] = step[k].insertv(j, e(900 + (h >> 32) as usize % 201) / e(1000));
            }
            input[k] *= inv_sqrt_n;
            // Phase advance per sample: 2 rate / fs (the phase spans 2 per period).
            step[k] = step[k] * V::splat(params.rate) * V::TWO / fs;
        }

        // Diffuser: stage s spans `diffusion_time / 2^(S - 1 - s)`. Line i of a stage sits
        // in a random one of N equal slots of the span, at a random point within it, with
        // a random sign.
        let stages = params.diffusion;
        assert!(stages <= MAX_DIFFUSION, "at most MAX_DIFFUSION diffuser stages");
        let mut diff_delay = [[V::Bits::splat(int(0)); K]; MAX_DIFFUSION];
        let mut diff_sign = [[V::ONE; K]; MAX_DIFFUSION];
        let mut longest = 0usize;
        for s in 0..stages {
            let span = params.diffusion_time * V::Element::from_int(sample_rate as thermite::LargeInt)
                / V::Element::from_int(1 << (stages - 1 - s));
            let mut slot = [0usize; 64];
            for (i, v) in slot.iter_mut().enumerate().take(n) {
                *v = i;
            }
            for i in (1..n).rev() {
                let h = hash1(params.seed ^ 0xD1FF_0000_0000_0000 ^ ((s as u64) << 32) ^ i as u64);
                slot.swap(i, (h % (i as u64 + 1)) as usize);
            }
            for k in 0..K {
                for j in 0..l {
                    let i = k * l + j;
                    let h = hash1(params.seed ^ 0xD1FF_5000_0000_0000 ^ ((s as u64) << 32) ^ i as u64);
                    let jitter = e((h >> 11) as usize % 1000) / e(1000);
                    let d = ((e(slot[i]) + jitter) * span / e(n)).to_usize().unwrap_or(0);
                    longest = longest.max(d);
                    diff_delay[s][k] = diff_delay[s][k].insertv(j, int(d as u32));
                    if h & 1 != 0 {
                        diff_sign[s][k] = diff_sign[s][k].insertv(j, -V::Element::ONE);
                    }
                }
            }
        }

        // In-loop allpasses: stage s spans `loop_allpass_time / 2^(S - 1 - s)`. Each line's
        // section sits at a random point of the span's upper half (at least one sample).
        let ap_stages = params.loop_allpass;
        assert!(ap_stages <= MAX_LOOP_ALLPASS, "at most MAX_LOOP_ALLPASS in-loop allpass stages");
        let mut ap_delay = [[V::Bits::splat(int(0)); K]; MAX_LOOP_ALLPASS];
        let mut m_loop = m;
        let mut ap_longest = 0usize;
        for s in 0..ap_stages {
            let span = params.loop_allpass_time * V::Element::from_int(sample_rate as thermite::LargeInt)
                / V::Element::from_int(1 << (ap_stages - 1 - s));
            for k in 0..K {
                for j in 0..l {
                    let i = k * l + j;
                    let h = hash1(params.seed ^ 0xA11B_A550_0000_0000 ^ ((s as u64) << 32) ^ i as u64);
                    let at = e(1000 + (h >> 11) as usize % 1000) / e(2000);
                    let d = (at * span).to_usize().unwrap_or(0).max(1);
                    ap_longest = ap_longest.max(d);
                    ap_delay[s][k] = ap_delay[s][k].insertv(j, int(d as u32));
                    m_loop[k] = m_loop[k].insertv(j, m_loop[k].extractv(j) + e(d));
                }
            }
        }
        let mut ap_phase = [V::ZERO; K];
        let mut ap_step = [V::ZERO; K];
        let mut jit_phase = [V::ZERO; K];
        let mut jit_step = [V::ZERO; K];
        for k in 0..K {
            for j in 0..l {
                let h = hash1(params.seed ^ 0x6A11_7000_0000_0000 ^ (k * l + j) as u64);
                ap_phase[k] = ap_phase[k].insertv(j, e((h >> 8) as usize % 2000) / e(1000) - V::Element::ONE);
                ap_step[k] = ap_step[k].insertv(j, e(900 + (h >> 24) as usize % 201) / e(1000));
                jit_phase[k] = jit_phase[k].insertv(j, e((h >> 36) as usize % 2000) / e(1000) - V::Element::ONE);
                jit_step[k] = jit_step[k].insertv(j, e(900 + (h >> 52) as usize % 201) / e(1000));
            }
            ap_step[k] = ap_step[k] * V::splat(params.loop_allpass_rate) * V::TWO / fs;
            jit_step[k] = jit_step[k] * V::splat(params.jitter_rate) * V::TWO / fs;
        }
        let ap_g0 = V::splat(params.loop_allpass_gain);

        // Ring sizes, checked: the unchecked tick relies on `buffer_len` not wrapping,
        // and gather indices are 32 bits (read as signed on x86), so every element index
        // stays below 2^31 (proved in `fdn_layout`).
        let Some(layout) = FdnLayout::new(n, max, depth, longest, stages, ap_longest, ap_stages) else {
            panic!("the network's buffer must stay below 2^31 elements");
        };

        let mut net = Self {
            layout,
            mi: m.map(|v| v.cast::<V::Bits>()),
            m,
            lo: [Section::IDENTITY; K],
            hi: [Section::IDENTITY; K],
            input,
            hadamard: Hadamard::new(),
            scale: inv_sqrt_n,
            depth: V::splat(params.depth),
            phase,
            phase0: phase,
            step,
            taps: [V::Bits::splat(int(0)); K],
            weights: [[V::ZERO; 4]; K],
            window: [[V::ZERO; 3]; K],
            countdown: 0,
            geq: [[Biquad::IDENTITY; OCTAVE_BANDS]; K],
            geq_bands: 0,
            diff_delay,
            diff_sign,
            m_loop,
            ap_delay,
            ap_att: [[V::ONE; K]; MAX_LOOP_ALLPASS],
            ap_g: [ap_g0; K],
            ap_s: [(V::ONE - ap_g0 * ap_g0).sqrt(); K],
            ap_g0,
            ap_depth: V::splat(params.loop_allpass_depth),
            ap_phase,
            ap_phase0: ap_phase,
            ap_step,
            jit_depth: V::splat(params.decay_jitter),
            jit_log: [V::ZERO; K],
            jit_phase,
            jit_phase0: jit_phase,
            jit_step,
            jit: [V::ONE; K],
            slow_countdown: 0,
        };
        net.set_decay(sample_rate, params.rt, params.xover);
        net
    }

    /// Sets the band decay times (seconds) and crossovers (Hz) and drops any octave EQ
    /// ([`set_octave_decay`](Self::set_octave_decay)). The shelf states keep running, so
    /// this can change between samples.
    #[inline(always)]
    pub fn set_decay(&mut self, sample_rate: u32, rt: [V::Element; 3], xover: [V::Element; 2]) {
        let fs = V::splat(V::Element::from_int(sample_rate as thermite::LargeInt));
        for k in 0..K {
            let (mut lo, mut hi) = absorption(self.m_loop[k], fs, rt, xover);
            (lo.s, hi.s) = (self.lo[k].s, self.hi[k].s);
            (self.lo[k], self.hi[k]) = (lo, hi);
        }
        self.geq_bands = 0;
        self.set_mid_reference(sample_rate, rt[1]);
    }

    /// Applies the mid-band decay time `t_mid` inside the loop: the jitter's reference,
    /// and the absorbent allpasses (Dahl and Jot): each section's delay of `d` samples
    /// loses the mid-band `$\gamma^d$`, `$\gamma = 10^{-3 / (f_s T)}$`, and the line's
    /// absorption gives that back, so the mid-band loss per second is the same whichever
    /// frequency spends longer in the allpasses (their group delay is uneven, most of
    /// all with `g` modulated).
    #[inline(always)]
    fn set_mid_reference(&mut self, sample_rate: u32, t_mid: V::Element) {
        let fs = V::splat(V::Element::from_int(sample_rate as thermite::LargeInt));
        let three: V = const_splat!(int <V::Element>: 3);
        let per = -(three * V::LN_10) / (fs * V::splat(t_mid));
        for k in 0..K {
            self.jit_log[k] = per * self.m_loop[k];
            // `with_delays` bounds `ap_stages` by MAX_LOOP_ALLPASS.
            for (att, delay) in self.ap_att.iter_mut().zip(&self.ap_delay).take(self.layout.ap_stages()) {
                att[k] = (per * delay[k].cast::<V>()).exp();
            }
            let back = (-(per * (self.m_loop[k] - self.m[k]))).exp();
            (self.lo[k].b0, self.lo[k].b1) = (self.lo[k].b0 * back, self.lo[k].b1 * back);
        }
    }

    /// Sets octave-band decay times (seconds, bands of [`octave_centers`]: 31.25 Hz to
    /// 16 kHz) through the two-stage absorption of [`geq`](super::geq): the shelves fix
    /// DC, Nyquist and the median, ten peak filters per line correct each band. Bands at
    /// or above `0.4 fs` are not equalized. Filter states keep running.
    #[inline(always)]
    #[may_panic]
    pub fn set_octave_decay(&mut self, sample_rate: u32, rt: [V::Element; OCTAVE_BANDS]) {
        for k in 0..K {
            let (mut lo, mut hi, mut bands) = octave_absorption(self.m_loop[k], sample_rate, &rt);
            (lo.s, hi.s) = (self.lo[k].s, self.hi[k].s);
            (self.lo[k], self.hi[k]) = (lo, hi);
            for (b, old) in bands.iter_mut().zip(&self.geq[k]) {
                (b.s1, b.s2) = (old.s1, old.s2);
            }
            self.geq[k] = bands;
        }
        self.geq_bands = active_bands::<V::Element>(sample_rate);
        // Band 5 is 1 kHz.
        self.set_mid_reference(sample_rate, rt[5]);
    }

    /// [`set_octave_decay`](Self::set_octave_decay) from octave-band T30s as a room
    /// measurement reports them (ISO 3382-1: octave-filtered impulse response, -5...-35 dB
    /// fit). An octave holds a range of decays and that fit leans toward the slowest, so a
    /// band's T30 reads longer than the decay at its centre wherever the targets slope.
    /// Each band's design decay is scaled by target over the T30 predicted from the
    /// network's own loop response ([`octave_t30`]), for `ROUNDS`
    /// passes, and kept within a factor 2 of the target.
    ///
    /// A band much shorter than both neighbours cannot fully reach its target: the
    /// neighbours' slower decays leak through the octave filter's skirts and set a floor
    /// under its T30. Such a band only gets closer than with `set_octave_decay`, while reachable
    /// targets converge. Bands from [`active_bands`] up keep their
    /// target.
    #[inline(always)]
    #[may_panic]
    pub fn set_octave_t30(&mut self, sample_rate: u32, t30: [V::Element; OCTAVE_BANDS])
    where
        V::Element: ScalarMath,
    {
        fit_octave_t30::<V, K>(self, sample_rate, t30);
    }

    /// Each line's loop attenuation in dB per pass at `frequency` Hz (line `k * LANES +
    /// j` in lane `j` of vector `k`): the absorption filter's magnitude. A line of `m`
    /// samples decays 60 dB in `-60 m / (fs dB)` seconds at that frequency.
    #[inline(always)]
    #[may_panic]
    pub fn loop_response_db(&self, sample_rate: u32, frequency: V::Element) -> [V; K] {
        let fs = V::splat(V::Element::from_int(sample_rate as thermite::LargeInt));
        let w = V::TWO * V::PI * V::splat(frequency) / fs;
        let mut out = [V::ZERO; K];
        for k in 0..K {
            let mut p = section_power(&self.lo[k], w) * section_power(&self.hi[k], w);
            for b in 0..self.geq_bands {
                p *= self.geq[k][b].power(w);
            }
            for s in 0..self.layout.ap_stages() {
                p *= self.ap_att[s][k] * self.ap_att[s][k];
            }
            out[k] = power_db(p);
        }
        out
    }

    /// Input gain of each line (`b`: seeded random signs over `sqrt(N)`).
    #[inline(always)]
    pub fn input_gains(&self) -> [V; K] {
        self.input
    }

    /// Elements of buffer the network needs (lines, diffuser and in-loop allpasses).
    #[inline(always)]
    pub fn buffer_len(&self) -> usize {
        self.layout.buffer_len()
    }

    /// Clears the filter, modulation, diffuser and allpass state. The caller zeroes the
    /// buffer.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.layout.rewind();
        self.countdown = 0;
        self.slow_countdown = 0;
        self.phase = self.phase0;
        self.ap_phase = self.ap_phase0;
        self.jit_phase = self.jit_phase0;
        self.ap_g = [self.ap_g0; K];
        self.ap_s = [(V::ONE - self.ap_g0 * self.ap_g0).sqrt(); K];
        self.jit = [V::ONE; K];
        for k in 0..K {
            self.lo[k].s = V::ZERO;
            self.hi[k].s = V::ZERO;
            for b in &mut self.geq[k] {
                (b.s1, b.s2) = (V::ZERO, V::ZERO);
            }
        }
    }

    /// Advances a phase wrapping in -1 ... 1 by `MOD_BLOCK` steps and returns the smooth
    /// LFO `4 p (1 - |p|)` at the new phase.
    #[inline(always)]
    fn lfo(phase: &mut V, step: V) -> V {
        let block = V::splat(V::Element::from_int(MOD_BLOCK as thermite::LargeInt));
        let p = step.mul_adde(block, *phase);
        let p = p - V::TWO * ((p + V::ONE) * V::HALF).floor();
        *phase = p;
        (p + p) * (V::TWO - (p + p).abs())
    }

    /// Advances the allpass-coefficient and jitter LFOs of vector `k` by `MOD_BLOCK`
    /// samples and recomputes its coefficients and jitter gain.
    #[inline(always)]
    fn update_slow(&mut self, k: usize) {
        if self.layout.ap_stages() > 0 && self.ap_depth.extract::<0>() != V::Element::ZERO {
            let lfo = Self::lfo(&mut self.ap_phase[k], self.ap_step[k]);
            let bound: V = const_splat!(ratio <V::Element>: 19 / 20);
            let g = self.ap_depth.mul_adde(lfo, self.ap_g0).max(-bound).min(bound);
            self.ap_g[k] = g;
            self.ap_s[k] = g.nmul_adde(g, V::ONE).sqrt();
        }
        if self.jit_depth.extract::<0>() != V::Element::ZERO {
            // Loop gain exp(jit_log T / T(t)) with T(t) = T (1 + d lfo): the factor on top
            // of the designed gain is exp(jit_log (1 / (1 + d lfo) - 1)).
            let lfo = Self::lfo(&mut self.jit_phase[k], self.jit_step[k]);
            let r = V::ONE / self.jit_depth.mul_adde(lfo, V::ONE) - V::ONE;
            self.jit[k] = (self.jit_log[k] * r).exp();
        }
    }

    /// Whether the allpass coefficients or the decay jitter move.
    #[inline(always)]
    fn slow_modulated(&self) -> bool {
        (self.layout.ap_stages() > 0 && self.ap_depth.extract::<0>() != V::Element::ZERO)
            || self.jit_depth.extract::<0>() != V::Element::ZERO
    }

    /// Element indices of in-loop allpass stage `s`'s delay output for the lanes of
    /// vector `k`, whose section delays are `delay` (`ap_delay[s][k]`).
    #[inline(always)]
    fn ap_indices(&self, s: usize, delay: V::Bits, k: usize) -> V::Bits {
        let n = Self::LINES;
        // `k * LANES < n`, so `base` is below the buffer length: exact as `u32`.
        let base = self.layout.index_u32(self.layout.ap_base(s) + k * V::LANES);
        let (ai, mask) = self.layout.allpasses_u32();
        let row = (V::Bits::splat(int(ai)) - delay) & V::Bits::splat(int(mask));
        row.mullo(V::Bits::splat(int(n as u32))) + V::Bits::splat(int(base)) + V::Bits::indexed()
    }

    /// Advances vector `k`'s LFOs by `MOD_BLOCK` samples and recomputes its modulated
    /// read: the integer delay and the Catmull-Rom weights of [`spline`] (its value for
    /// each unit sample), so a sample is four gathers and four FMAs.
    #[inline(always)]
    fn update_taps(&mut self, k: usize) {
        let lfo = Self::lfo(&mut self.phase[k], self.step[k]);
        let tap = self.depth.mul_adde(lfo, self.m[k]);
        let floor = tap.floor();
        let t = tap - floor;
        let (o, z) = (V::ONE, V::ZERO);
        self.taps[k] = floor.cast::<V::Bits>();
        self.weights[k] = [
            spline(o, z, z, z, t),
            spline(z, o, z, z, t),
            spline(z, z, o, z, t),
            spline(z, z, z, o, t),
        ];
    }

    /// Element indices of each line's sample `delay + 1 - offset` rows back, for the
    /// lanes of vector `k`.
    #[inline(always)]
    fn indices(&self, k: usize, delay: V::Bits, offset: i32) -> V::Bits {
        let n = Self::LINES;
        let (i, mask) = self.layout.lines_u32();
        let row = V::Bits::splat(int(i)) - delay + V::Bits::splat(int(offset as u32));
        (row & V::Bits::splat(int(mask))).mullo(V::Bits::splat(int(n as u32)))
            + V::Bits::splat(int((k * V::LANES) as u32))
            + V::Bits::indexed()
    }

    /// Element indices of diffuser stage `s`'s sample `delay` rows before row `di`, for
    /// the lanes of vector `k` (`delay` is `diff_delay[s][k]`).
    #[inline(always)]
    fn diff_indices(&self, s: usize, delay: V::Bits, k: usize) -> V::Bits {
        let n = Self::LINES;
        // `k * LANES < n`, so `base` is below the buffer length: exact as `u32`.
        let base = self.layout.index_u32(self.layout.diff_base(s) + k * V::LANES);
        let (di, mask) = self.layout.diffuser_u32();
        let row = (V::Bits::splat(int(di)) - delay) & V::Bits::splat(int(mask));
        row.mullo(V::Bits::splat(int(n as u32))) + V::Bits::splat(int(base)) + V::Bits::indexed()
    }
}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits + TranscendentalMath, const K: usize> Fdn<V, K>
where
    <V::Bits as GenericVector>::Element: NumCast,
    <V::Unsigned as GenericVector>::Element: NumCast,
    V::Bits: VectorIndices<V>,
{
    /// One sample: `x` in, the `LINES` absorbed line outputs out (line `k * LANES + j`
    /// in lane `j` of vector `k`), with the network's memory in `buf`
    /// ([`buffer_len`](Self::buffer_len) elements, the same buffer every call).
    ///
    /// # Panics
    ///
    /// If `buf` is shorter than [`buffer_len`](Self::buffer_len).
    /// [`tick_unchecked_p`](Self::tick_unchecked_p) is the form with no panic.
    #[inline(always)]
    #[may_panic]
    pub fn tick_p<P: Policy>(&mut self, buf: &mut [V::Element], x: V::Element) -> [V; K] {
        assert!(buf.len() >= self.buffer_len(), "buffer shorter than the network needs");
        // SAFETY: just checked.
        unsafe { self.tick_unchecked_p::<P>(buf, x) }
    }

    /// [`tick_p`](Self::tick_p) with no bounds checks on `buf`: nothing in it can panic.
    ///
    /// # Safety
    ///
    /// `buf` holds at least [`buffer_len`](Self::buffer_len) elements.
    #[inline(always)]
    pub unsafe fn tick_unchecked_p<P: Policy>(&mut self, buf: &mut [V::Element], x: V::Element) -> [V; K] {
        // SAFETY: the caller's contract is `step_unchecked`'s.
        unsafe {
            if self.modulated() {
                self.step_unchecked::<P, true>(buf, x).0
            } else {
                self.step_unchecked::<P, false>(buf, x).0
            }
        }
    }

    /// Whether the delays are modulated (`depth != 0`).
    #[inline(always)]
    pub fn modulated(&self) -> bool {
        self.depth.extract::<0>() != V::Element::ZERO
    }

    /// One sample with the modulation path fixed at compile time.
    #[inline(always)]
    #[may_panic]
    fn step<P: Policy, const MODULATED: bool>(&mut self, buf: &mut [V::Element], x: V::Element) -> ([V; K], [V; K]) {
        assert!(buf.len() >= self.buffer_len(), "buffer shorter than the network needs");
        // SAFETY: just checked.
        unsafe { self.step_unchecked::<P, MODULATED>(buf, x) }
    }

    /// [`step`](Self::step) with no bounds checks on `buf`.
    ///
    /// Every buffer access is a whole row of one of the rings `buffer_len` lays end to end:
    /// the lines (`rows` rows of `n` from 0), then `diff_stages` diffuser rings of
    /// `diff_rows`, then `ap_stages` allpass rings of `ap_rows`. Ring rows are masked by
    /// the ring's power-of-two size (`i`, `di`, `ai` on every advance, the gather rows in
    /// `indices`, `diff_indices`, `ap_indices`), and lanes are `k * LANES + j < n`.
    ///
    /// # Safety
    ///
    /// `buf` holds at least [`buffer_len`](Self::buffer_len) elements.
    #[inline(always)]
    unsafe fn step_unchecked<P: Policy, const MODULATED: bool>(
        &mut self,
        buf: &mut [V::Element],
        x: V::Element,
    ) -> ([V; K], [V; K]) {
        let l = V::LANES;
        if self.slow_modulated() {
            if self.slow_countdown == 0 {
                for k in 0..K {
                    self.update_slow(k);
                }
                self.slow_countdown = MOD_BLOCK - 1;
            } else {
                self.slow_countdown -= 1;
            }
        }
        let mut a = [V::ZERO; K];
        // Between tap refreshes the read slides one row per sample, so only the newest
        // row is gathered. Taps are at least 3 rows back (`with_delays`), so the rows kept
        // were written before they were read.
        let fresh = self.countdown == 0;
        for k in 0..K {
            let b: &[V::Element] = buf;
            let s = if MODULATED {
                if fresh {
                    self.update_taps(k);
                }
                let (d, w) = (self.taps[k], self.weights[k]);
                // SAFETY (all reads): masked line rows, below `rows * n <= buffer_len()`.
                unsafe {
                    let r1 = read(b, self.indices(k, d, 1));
                    let [r0, rm1, rm2] = if fresh {
                        [
                            read(b, self.indices(k, d, 0)),
                            read(b, self.indices(k, d, -1)),
                            read(b, self.indices(k, d, -2)),
                        ]
                    } else {
                        self.window[k]
                    };
                    self.window[k] = [r1, r0, rm1];
                    let s = w[0] * r1;
                    let s = w[1].mul_adde(r0, s);
                    let s = w[2].mul_adde(rm1, s);
                    w[3].mul_adde(rm2, s)
                }
            } else {
                // SAFETY: as above.
                unsafe { read(b, self.indices(k, self.mi[k], 0)) }
            };
            // In-loop allpasses, orthogonal form: y = g s + c w, u = c s - g w. Each
            // section writes row `ai` of its ring and reads at least one row back, so
            // writing as it goes never overwrites a row still to be read.
            let mut s = s;
            let (g, c) = (self.ap_g[k], self.ap_s[k]);
            // `with_delays` bounds `ap_stages` by MAX_LOOP_ALLPASS, so `take` ends the loop.
            let stages = self.ap_delay.iter().zip(&self.ap_att).take(self.layout.ap_stages());
            for (st, (delay, att)) in stages.enumerate() {
                // SAFETY: masked rows of stage `st < ap_stages`'s ring, inside `buffer_len()`.
                let w = unsafe { read::<V>(buf, self.ap_indices(st, delay[k], k)) } * att[k];
                let u = g.nmul_adde(w, c * s);
                s = g.mul_adde(s, c * w);
                let row = self.layout.ap_row(st);
                // SAFETY: stage `st`'s write row holds `n` elements inside `buffer_len()`
                // (proved in `fdn_layout`), and lanes `k * l .. + l` are below `n`.
                unsafe { flush::<V, P>(u).store_unaligned(buf.as_mut_ptr().add(row + k * l)) };
            }
            let mut y = self.hi[k].tick::<P>(self.lo[k].tick::<P>(s));
            // `geq_bands` is `active_bands(..) <= OCTAVE_BANDS`, so `take` ends the loop.
            for band in self.geq[k].iter_mut().take(self.geq_bands) {
                y = band.tick::<P>(y);
            }
            a[k] = y * self.jit[k];
        }
        if self.layout.ap_stages() > 0 {
            self.layout.advance_allpasses();
        }
        if MODULATED {
            self.countdown = if self.countdown == 0 {
                MOD_BLOCK - 1
            } else {
                self.countdown - 1
            };
        }
        let mut q = a;
        self.hadamard.apply(&mut q);
        let xv = V::splat(x);
        if self.layout.diff_stages() == 0 {
            // SAFETY (all stores): the lines' write row holds `n` elements inside
            // `buffer_len()` (proved in `fdn_layout`).
            let row = unsafe { buf.as_mut_ptr().add(self.layout.line_row()) };
            for k in 0..K {
                q[k] *= self.scale;
                unsafe { flush::<V, P>(self.input[k].mul_adde(xv, q[k])).store_unaligned(row.add(k * l)) };
            }
        } else {
            let mut u = [V::ZERO; K];
            for k in 0..K {
                u[k] = self.input[k] * xv;
            }
            // SAFETY: the caller's contract is `diffuse`'s.
            let u = unsafe { self.diffuse::<P>(buf, u) };
            // SAFETY (all stores): as above.
            let row = unsafe { buf.as_mut_ptr().add(self.layout.line_row()) };
            for k in 0..K {
                q[k] *= self.scale;
                unsafe { flush::<V, P>(q[k] + u[k]).store_unaligned(row.add(k * l)) };
            }
        }
        self.layout.advance_lines();
        (a, q)
    }

    /// The feedforward diffuser (Signalsmith's "Let's write a reverb" diffuser on lanes):
    /// per stage, write the line inputs, read each line its own delay back, flip its sign,
    /// mix by the normalized Hadamard. Orthogonal, so the input energy is kept.
    ///
    /// # Safety
    ///
    /// `buf` holds at least [`buffer_len`](Self::buffer_len) elements.
    #[inline(always)]
    unsafe fn diffuse<P: Policy>(&mut self, buf: &mut [V::Element], mut u: [V; K]) -> [V; K] {
        let l = V::LANES;
        // `with_delays` bounds `diff_stages` by MAX_DIFFUSION, so `take` ends the loop.
        let stages = self.diff_delay.iter().zip(&self.diff_sign).take(self.layout.diff_stages());
        for (s, (delay, sign)) in stages.enumerate() {
            // SAFETY (all stores): stage `s`'s write row holds `n` elements inside
            // `buffer_len()` (proved in `fdn_layout`), and lanes `k * l .. + l` are below `n`.
            let dst = unsafe { buf.as_mut_ptr().add(self.layout.diff_row(s)) };
            for k in 0..K {
                unsafe { flush::<V, P>(u[k]).store_unaligned(dst.add(k * l)) };
            }
            let b: &[V::Element] = buf;
            for k in 0..K {
                // SAFETY: masked rows of stage `s`'s ring, inside `buffer_len()`.
                u[k] = unsafe { read::<V>(b, self.diff_indices(s, delay[k], k)) } * sign[k];
            }
            self.hadamard.apply(&mut u);
            for v in &mut u {
                *v *= self.scale;
            }
        }
        self.layout.advance_diffuser();
        u
    }

    /// [`tick_p`](Self::tick_p) under [`DefaultAudioPolicy`].
    #[inline(always)]
    #[may_panic]
    pub fn tick(&mut self, buf: &mut [V::Element], x: V::Element) -> [V; K] {
        self.tick_p::<DefaultAudioPolicy>(buf, x)
    }

    /// One sample, stereo: two decorrelated mixes of the lines (Hadamard rows 1 and 2,
    /// scaled `1 / sqrt(N)`), under policy `P` (its denormal behavior). A 2-line network
    /// has only rows 0 and 1 and gives rows 1 and 0; a 1-line network gives row 0 twice.
    ///
    /// # Panics
    ///
    /// If `buf` is shorter than [`buffer_len`](Self::buffer_len).
    /// [`tick_stereo_unchecked_p`](Self::tick_stereo_unchecked_p) is the form with no panic.
    #[inline(always)]
    #[may_panic]
    pub fn tick_stereo_p<P: Policy>(&mut self, buf: &mut [V::Element], x: V::Element) -> (V::Element, V::Element) {
        assert!(buf.len() >= self.buffer_len(), "buffer shorter than the network needs");
        // SAFETY: just checked.
        unsafe { self.tick_stereo_unchecked_p::<P>(buf, x) }
    }

    /// [`tick_stereo_p`](Self::tick_stereo_p) with no bounds checks on `buf`: nothing in
    /// it can panic.
    ///
    /// # Safety
    ///
    /// `buf` holds at least [`buffer_len`](Self::buffer_len) elements.
    #[inline(always)]
    pub unsafe fn tick_stereo_unchecked_p<P: Policy>(
        &mut self,
        buf: &mut [V::Element],
        x: V::Element,
    ) -> (V::Element, V::Element) {
        // SAFETY: the caller's contract is `step_stereo_unchecked`'s.
        unsafe {
            if self.modulated() {
                self.step_stereo_unchecked::<P, true>(buf, x)
            } else {
                self.step_stereo_unchecked::<P, false>(buf, x)
            }
        }
    }

    /// [`tick_stereo_p`](Self::tick_stereo_p) under [`DefaultAudioPolicy`].
    #[inline(always)]
    #[may_panic]
    pub fn tick_stereo(&mut self, buf: &mut [V::Element], x: V::Element) -> (V::Element, V::Element) {
        self.tick_stereo_p::<DefaultAudioPolicy>(buf, x)
    }

    #[inline(always)]
    #[may_panic]
    fn step_stereo<P: Policy, const MODULATED: bool>(
        &mut self,
        buf: &mut [V::Element],
        x: V::Element,
    ) -> (V::Element, V::Element) {
        assert!(buf.len() >= self.buffer_len(), "buffer shorter than the network needs");
        // SAFETY: just checked.
        unsafe { self.step_stereo_unchecked::<P, MODULATED>(buf, x) }
    }

    /// [`step_stereo`](Self::step_stereo) with no bounds checks on `buf`.
    ///
    /// # Safety
    ///
    /// `buf` holds at least [`buffer_len`](Self::buffer_len) elements.
    #[inline(always)]
    unsafe fn step_stereo_unchecked<P: Policy, const MODULATED: bool>(
        &mut self,
        buf: &mut [V::Element],
        x: V::Element,
    ) -> (V::Element, V::Element) {
        // Entries 1 and 2 of the feedback mix `H a / sqrt(N)` are the stereo rows.
        // SAFETY: the caller's contract is `step_unchecked`'s.
        let (_, q) = unsafe { self.step_unchecked::<P, MODULATED>(buf, x) };
        // Rows are taken modulo the line count, which `with_delays` makes a power of two
        // (1 or 2 lines would have no row 2). All constants, so no check remains.
        let (l, n) = (V::LANES, Self::LINES.max(1));
        let (r1, r2) = (1 % n, 2 % n);
        (q[r1 / l].extractv(r1 % l), q[r2 / l].extractv(r2 % l))
    }
}

/// [`Fdn::set_octave_t30`]'s body.
#[thermite::dispatch(V, outline)]
fn fit_octave_t30<V, const K: usize>(net: &mut Fdn<V, K>, sample_rate: u32, t30: [V::Element; OCTAVE_BANDS])
where
    V: FloatVectorWithBits + TranscendentalMath,
    V::Element: ScalarMath,
    <V::Bits as GenericVector>::Element: NumCast,
    <V::Unsigned as GenericVector>::Element: NumCast,
{
    const ROUNDS: usize = 6;
    let fs = V::Element::from_int(sample_rate as thermite::LargeInt);
    let freq = curve_frequencies::<V::Element>(sample_rate);
    let bands = active_bands::<V::Element>(sample_rate);
    let lines = V::Element::from_int(Fdn::<V, K>::LINES as thermite::LargeInt);
    let mut rt = t30;
    for _ in 0..ROUNDS {
        net.set_octave_decay(sample_rate, rt);
        // Line-mean loss per sample in dB at each grid point, as a T60.
        let mut t60 = [V::Element::ZERO; CURVE_POINTS];
        for (t, &f) in t60.iter_mut().zip(&freq) {
            let db = net.loop_response_db(sample_rate, f);
            let mut gamma = V::Element::ZERO;
            for k in 0..K {
                let per = db[k] / net.m_loop[k];
                for j in 0..V::LANES {
                    gamma = gamma + per.extractv(j);
                }
            }
            *t = -const { <V::Element as FloatElement>::ConstInt::<60>::VALUE } * lines / (fs * gamma);
        }
        for b in 0..bands {
            if let Some(p) = octave_t30(sample_rate, &freq, &t60, b) {
                let (lo, hi) = (
                    t30[b] * const { <V::Element as FloatElement>::ConstRatio::<1, 2>::VALUE },
                    t30[b] * const { <V::Element as FloatElement>::ConstInt::<2>::VALUE },
                );
                let r = rt[b] * t30[b] / p;
                rt[b] = if r < lo {
                    lo
                } else if r > hi {
                    hi
                } else {
                    r
                };
            }
        }
    }
    net.set_octave_decay(sample_rate, rt);
}

/// Runs `net` over mono `input`, writing stereo frames `[T][2]` to `output`.
///
/// # Panics
///
/// If `output` is not two frames per input sample.
#[inline(always)]
pub fn process_stereo<V, const K: usize>(
    net: &mut Fdn<V, K>,
    buf: &mut [V::Element],
    input: &[V::Element],
    output: &mut [V::Element],
) where
    V: FloatVectorWithBits + TranscendentalMath,
    <V::Bits as GenericVector>::Element: NumCast,
    <V::Unsigned as GenericVector>::Element: NumCast,
    V::Bits: VectorIndices<V>,
{
    process_stereo_p::<V, K, DefaultAudioPolicy>(net, buf, input, output);
}

/// [`process_stereo`] under policy `P` (its denormal behavior).
#[thermite::dispatch(V)]
pub fn process_stereo_p<V, const K: usize, P: Policy>(
    net: &mut Fdn<V, K>,
    buf: &mut [V::Element],
    input: &[V::Element],
    output: &mut [V::Element],
) where
    V: FloatVectorWithBits + TranscendentalMath,
    <V::Bits as GenericVector>::Element: NumCast,
    <V::Unsigned as GenericVector>::Element: NumCast,
    V::Bits: VectorIndices<V>,
{
    assert_eq!(output.len(), 2 * input.len(), "two output samples per input sample");
    if net.modulated() {
        stereo_loop::<V, K, P, true>(net, buf, input, output)
    } else {
        stereo_loop::<V, K, P, false>(net, buf, input, output)
    }
}

#[inline(always)]
fn stereo_loop<V, const K: usize, P: Policy, const MODULATED: bool>(
    net: &mut Fdn<V, K>,
    buf: &mut [V::Element],
    input: &[V::Element],
    output: &mut [V::Element],
) where
    V: FloatVectorWithBits + TranscendentalMath,
    <V::Bits as GenericVector>::Element: NumCast,
    <V::Unsigned as GenericVector>::Element: NumCast,
    V::Bits: VectorIndices<V>,
{
    for (x, frame) in input.iter().zip(output.as_chunks_mut::<2>().0) {
        let (l, r) = net.step_stereo::<P, MODULATED>(buf, *x);
        frame[0] = l;
        frame[1] = r;
    }
}

/// [`process_stereo`] with the two decorrelated outputs mixed by `mix` to its
/// frequency-dependent coherence (see [`coherence`](super::coherence)).
///
/// # Panics
///
/// If `output` is not two frames per input sample.
#[inline(always)]
pub fn process_stereo_coherent<V, const K: usize>(
    net: &mut Fdn<V, K>,
    mix: &mut CoherenceMix<V>,
    buf: &mut [V::Element],
    input: &[V::Element],
    output: &mut [V::Element],
) where
    V: FloatVectorWithBits + TranscendentalMath,
    <V::Bits as GenericVector>::Element: NumCast,
    <V::Unsigned as GenericVector>::Element: NumCast,
    V::Bits: VectorIndices<V>,
{
    process_stereo_coherent_p::<V, K, DefaultAudioPolicy>(net, mix, buf, input, output);
}

/// [`process_stereo_coherent`] under policy `P` (its denormal behavior).
#[thermite::dispatch(V)]
pub fn process_stereo_coherent_p<V, const K: usize, P: Policy>(
    net: &mut Fdn<V, K>,
    mix: &mut CoherenceMix<V>,
    buf: &mut [V::Element],
    input: &[V::Element],
    output: &mut [V::Element],
) where
    V: FloatVectorWithBits + TranscendentalMath,
    <V::Bits as GenericVector>::Element: NumCast,
    <V::Unsigned as GenericVector>::Element: NumCast,
    V::Bits: VectorIndices<V>,
{
    assert_eq!(output.len(), 2 * input.len(), "two output samples per input sample");
    if net.modulated() {
        coherent_loop::<V, K, P, true>(net, mix, buf, input, output)
    } else {
        coherent_loop::<V, K, P, false>(net, mix, buf, input, output)
    }
}

#[inline(always)]
fn coherent_loop<V, const K: usize, P: Policy, const MODULATED: bool>(
    net: &mut Fdn<V, K>,
    mix: &mut CoherenceMix<V>,
    buf: &mut [V::Element],
    input: &[V::Element],
    output: &mut [V::Element],
) where
    V: FloatVectorWithBits + TranscendentalMath,
    <V::Bits as GenericVector>::Element: NumCast,
    <V::Unsigned as GenericVector>::Element: NumCast,
    V::Bits: VectorIndices<V>,
{
    for (x, frame) in input.iter().zip(output.as_chunks_mut::<2>().0) {
        let (l, r) = net.step_stereo::<P, MODULATED>(buf, *x);
        (frame[0], frame[1]) = mix.tick_p::<P>(l, r);
    }
}

/// Runs `net` over mono `input`, writing every line's output as a frame `[T][LINES]`
/// (16 lines: a 3rd-order ambisonic diffuse tail before SN3D scaling).
///
/// # Panics
///
/// If `output` is not `LINES` frames per input sample.
#[inline(always)]
pub fn process_lines<V, const K: usize>(
    net: &mut Fdn<V, K>,
    buf: &mut [V::Element],
    input: &[V::Element],
    output: &mut [V::Element],
) where
    V: FloatVectorWithBits + TranscendentalMath,
    <V::Bits as GenericVector>::Element: NumCast,
    <V::Unsigned as GenericVector>::Element: NumCast,
    V::Bits: VectorIndices<V>,
{
    process_lines_p::<V, K, DefaultAudioPolicy>(net, buf, input, output);
}

/// [`process_lines`] under policy `P` (its denormal behavior).
#[thermite::dispatch(V)]
pub fn process_lines_p<V, const K: usize, P: Policy>(
    net: &mut Fdn<V, K>,
    buf: &mut [V::Element],
    input: &[V::Element],
    output: &mut [V::Element],
) where
    V: FloatVectorWithBits + TranscendentalMath,
    <V::Bits as GenericVector>::Element: NumCast,
    <V::Unsigned as GenericVector>::Element: NumCast,
    V::Bits: VectorIndices<V>,
{
    assert_eq!(output.len(), K * V::LANES * input.len(), "one frame per input sample");
    if net.modulated() {
        lines_loop::<V, K, P, true>(net, buf, input, output)
    } else {
        lines_loop::<V, K, P, false>(net, buf, input, output)
    }
}

#[inline(always)]
fn lines_loop<V, const K: usize, P: Policy, const MODULATED: bool>(
    net: &mut Fdn<V, K>,
    buf: &mut [V::Element],
    input: &[V::Element],
    output: &mut [V::Element],
) where
    V: FloatVectorWithBits + TranscendentalMath,
    <V::Bits as GenericVector>::Element: NumCast,
    <V::Unsigned as GenericVector>::Element: NumCast,
    V::Bits: VectorIndices<V>,
{
    let (l, n) = (V::LANES, K * V::LANES);
    for (x, frame) in input.iter().zip(output.chunks_exact_mut(n)) {
        let (a, _) = net.step::<P, MODULATED>(buf, *x);
        for k in 0..K {
            a[k].copy_to_slice(&mut frame[k * l..][..l]);
        }
    }
}

/// [`Fdn`] with its buffer allocated.
#[cfg(feature = "alloc")]
pub struct OwnedFdn<V: FloatVectorWithBits, const K: usize> {
    /// The network. Its delay memory is the allocated buffer.
    pub net: Fdn<V, K>,
    buf: alloc::vec::Vec<V::Element>,
}

#[thermite::no_panic_all]
#[cfg(feature = "alloc")]
impl<V: FloatVectorWithBits + TranscendentalMath, const K: usize> OwnedFdn<V, K>
where
    <V::Bits as GenericVector>::Element: NumCast,
    <V::Unsigned as GenericVector>::Element: NumCast,
    V::Bits: VectorIndices<V>,
{
    /// Allocates a zeroed buffer for `net`.
    #[inline(always)]
    #[may_panic]
    pub fn new(net: Fdn<V, K>) -> Self {
        let buf = alloc::vec![V::Element::ZERO; net.buffer_len()];
        Self { net, buf }
    }

    /// One sample: [`Fdn::tick`] in the owned buffer.
    #[inline(always)]
    #[may_panic]
    pub fn tick(&mut self, x: V::Element) -> [V; K] {
        self.net.tick(&mut self.buf, x)
    }

    /// One stereo sample: [`Fdn::tick_stereo`] in the owned buffer.
    #[inline(always)]
    #[may_panic]
    pub fn tick_stereo(&mut self, x: V::Element) -> (V::Element, V::Element) {
        self.net.tick_stereo(&mut self.buf, x)
    }

    /// See [`process_stereo`].
    #[inline(always)]
    #[may_panic]
    pub fn process_stereo(&mut self, input: &[V::Element], output: &mut [V::Element]) {
        process_stereo::<V, K>(&mut self.net, &mut self.buf, input, output);
    }

    /// See [`process_stereo_coherent`].
    #[inline(always)]
    #[may_panic]
    pub fn process_stereo_coherent(
        &mut self,
        mix: &mut CoherenceMix<V>,
        input: &[V::Element],
        output: &mut [V::Element],
    ) {
        process_stereo_coherent::<V, K>(&mut self.net, mix, &mut self.buf, input, output);
    }

    /// See [`process_lines`].
    #[inline(always)]
    #[may_panic]
    pub fn process_lines(&mut self, input: &[V::Element], output: &mut [V::Element]) {
        process_lines::<V, K>(&mut self.net, &mut self.buf, input, output);
    }

    /// Clears the network and zeroes its buffer.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.net.reset();
        self.buf.fill(V::Element::ZERO);
    }
}
