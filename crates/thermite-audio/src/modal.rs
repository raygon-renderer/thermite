//! Modal synthesis: banks of decaying two-pole resonators, one mode per lane.
//!
//! - [`ModalBank`]: a resonator per lane, `y[n] = 2 r cos(theta) y[n-1] - r^2 y[n-2] + g
//!   x[n]`, tuned by frequency, T60 and gain. Its impulse response is
//!   `$g r^n \sin((n + 1) \theta) / \sin\theta$`.
//! - [`render_modes`]: drives banks with one mono input and sums every mode into one
//!   output.
//! - [`modal_ir`]: a synthetic impulse response of random modes whose T60 follows a
//!   piecewise curve over frequency ([`t60_at`]), the modal reverberator idea of
//!   J.-M. Adrien, "The missing link: modal synthesis" (in De Poli, Piccialli and Roads,
//!   *Representations of Musical Signals*, MIT Press, 1991) and of Abel, Coffin and
//!   Spratt, "A modal architecture for artificial reverberation", JASA 134(5), 2013.

use thermite::math::TranscendentalMathWithPolicy;
use thermite::math::policy::Policy;
use thermite::prelude::*;
use thermite_rng::distr::{self, RandomVector};

use thermite_dsp::math::flush;
use thermite_dsp::node::Node;
use crate::policy::DefaultAudioPolicy;
use thermite_dsp::random::{DefaultRng, Rng, SeedLanes, WordRng};

/// Pole radius `r = 10^(-3 / (t60 fs))` (60 dB of decay in `t60` seconds) and
/// `theta = 2 pi f / fs` as `(r, cos(theta))`.
#[inline(always)]
#[thermite::no_panic]
fn pole<V: TranscendentalMathWithPolicy>(sample_rate: V, frequency: V, t60: V) -> (V, V) {
    let three: V = thermite::const_splat!(int <V::Element>: 3);
    let r = (-(three * V::LN_10) / (t60 * sample_rate)).exp();
    let c = (V::TWO * frequency / sample_rate).cos_pi();
    (r, c)
}

/// A two-pole resonator per lane: `y[n] = a1 y[n-1] + a2 y[n-2] + g x[n]` with `a1 = 2 r
/// cos(theta)`, `a2 = -r^2`, `theta = 2 pi frequency / fs` and `r = 10^(-3 / (t60 fs))`,
/// so a mode rings at `frequency` Hz and falls 60 dB in `t60` seconds.
///
/// A unit impulse gives `$g r^n \sin((n + 1)\theta) / \sin\theta$`, whose peak gain is
/// about `$g / ((1 - r) \sin\theta)$` at resonance. Each lane is its own mode. To hear a
/// sum of modes, add the lanes ([`render_modes`]).
#[derive(Debug, Clone, Copy)]
pub struct ModalBank<V> {
    a1: V,
    a2: V,
    /// Input gain per lane.
    pub gain: V,
    y1: V,
    y2: V,
    /// The state at construction, restored by [`Node::reset`].
    y0: (V, V),
}

#[thermite::no_panic_all]
impl<V: TranscendentalMathWithPolicy> ModalBank<V> {
    /// Silent modes at `frequency` Hz decaying 60 dB in `t60` seconds, with input gain
    /// `gain`.
    #[inline(always)]
    pub fn new(sample_rate: V, frequency: V, t60: V, gain: V) -> Self {
        let mut bank = Self {
            a1: V::ZERO,
            a2: V::ZERO,
            gain,
            y1: V::ZERO,
            y2: V::ZERO,
            y0: (V::ZERO, V::ZERO),
        };
        bank.tune(sample_rate, frequency, t60);
        bank
    }

    /// Modes already ringing: with no input, sample `n` (from the next tick) is
    /// `amplitude r^n sin(n theta + 2 pi phase)` (`phase` in cycles). The input gain is
    /// 1.
    ///
    /// The state is the free response one and two samples before the start, which
    /// grows as `1 / r^2`: fine for any audible T60, not for `t60` near zero.
    #[inline(always)]
    pub fn ringing(sample_rate: V, frequency: V, t60: V, amplitude: V, phase: V) -> Self {
        let (r, c) = pole(sample_rate, frequency, t60);
        let half_turns = V::TWO * frequency / sample_rate;
        let p = V::TWO * phase;
        let inv_r = V::ONE / r;
        let y1 = amplitude * inv_r * (p - half_turns).sin_pi();
        let y2 = amplitude * (inv_r * inv_r) * (p - V::TWO * half_turns).sin_pi();
        Self {
            a1: V::TWO * r * c,
            a2: -(r * r),
            gain: V::ONE,
            y1,
            y2,
            y0: (y1, y2),
        }
    }

    /// Retunes the modes, keeping their state.
    #[inline(always)]
    pub fn tune(&mut self, sample_rate: V, frequency: V, t60: V) {
        let (r, c) = pole(sample_rate, frequency, t60);
        self.a1 = V::TWO * r * c;
        self.a2 = -(r * r);
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> ModalBank<V> {
    /// Silences every mode. [`Node::reset`] instead returns to the construction state,
    /// which for [`ringing`](Self::ringing) modes is ringing.
    #[inline(always)]
    pub fn silence(&mut self) {
        (self.y1, self.y2) = (V::ZERO, V::ZERO);
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> Node<V> for ModalBank<V> {
    // One FMA on y[n-1] per sample. The y[n-2] and input terms are off the chain.
    const LATENCY: usize = 4;
    const FMA_OPS: usize = 3;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        let y = flush::<V, P>(self.a1.mul_adde(self.y1, self.a2.mul_adde(self.y2, self.gain * x)));
        (self.y2, self.y1) = (self.y1, y);
        y
    }

    #[inline(always)]
    fn reset(&mut self) {
        (self.y1, self.y2) = self.y0;
    }
}

/// Adds `K` banks' summed modes into `out`, each mode driven by `input` (zero past its
/// end).
#[inline(always)]
fn sum_tile<V: FloatVector, P: Policy, const K: usize>(
    banks: &mut [ModalBank<V>],
    input: &[V::Element],
    out: &mut [V::Element],
) {
    let banks: &mut [ModalBank<V>; K] = banks.try_into().expect("tile of K banks");
    let n_in = input.len().min(out.len());
    for t in 0..out.len() {
        let x = V::splat(if t < n_in { input[t] } else { V::Element::ZERO });
        let mut s = banks[0].tick_p::<P>(x);
        for k in 1..K {
            s += banks[k].tick_p::<P>(x);
        }
        out[t] = out[t] + s.sum_elements();
    }
}

/// Adds every mode of every bank into `out`, all driven by the mono `input` (zero past
/// its end, empty for banks made [`ringing`](ModalBank::ringing)). The banks advance by
/// `out.len()` samples.
#[inline(always)]
#[thermite::no_panic]
pub fn render_modes<V: FloatVector>(banks: &mut [ModalBank<V>], input: &[V::Element], out: &mut [V::Element]) {
    render_modes_p::<V, DefaultAudioPolicy>(banks, input, out);
}

/// [`render_modes`] under policy `P` (its denormal behavior), four banks at a time so
/// their recursions overlap.
#[thermite::dispatch(V)]
#[thermite::no_panic]
pub fn render_modes_p<V: FloatVector, P: Policy>(
    banks: &mut [ModalBank<V>],
    input: &[V::Element],
    out: &mut [V::Element],
) {
    sum_banks::<V, P>(banks, input, out);
}

/// [`render_modes_p`]' body.
#[inline(always)]
fn sum_banks<V: FloatVector, P: Policy>(banks: &mut [ModalBank<V>], input: &[V::Element], out: &mut [V::Element]) {
    let n = banks.len();
    let mut j = 0;
    while j + 4 <= n {
        sum_tile::<V, P, 4>(&mut banks[j..j + 4], input, out);
        j += 4;
    }
    while j < n {
        sum_tile::<V, P, 1>(&mut banks[j..j + 1], input, out);
        j += 1;
    }
}

/// The T60 curve of `anchors`, `(frequency Hz, T60 s)` pairs in strictly increasing
/// frequency: linear in `log2(frequency)` between anchors and constant beyond the
/// first and last. Equal T60s at neighboring anchors make a flat band, so `[(f1, low),
/// (c1, low), (c2, mid), (c3, mid), (c4, high)]` is a three-band curve with crossovers
/// over `c1...c2` and `c3...c4`.
///
/// # Panics
///
/// If `anchors` is empty.
#[inline(always)]
pub fn t60_at<V: TranscendentalMathWithPolicy>(anchors: &[(V::Element, V::Element)], frequency: V) -> V {
    assert!(!anchors.is_empty(), "at least one T60 anchor");
    let lf = frequency.log2();
    let mut t60 = V::splat(anchors[0].1);
    for w in anchors.windows(2) {
        let ((f0, t0), (f1, t1)) = (w[0], w[1]);
        let l0 = V::splat(f0).log2();
        let u = ((lf - l0) / (V::splat(f1).log2() - l0)).clamp(V::ZERO, V::ONE);
        let seg = V::splat(t0) + (V::splat(t1) - V::splat(t0)) * u;
        t60 = lf.cmp_ge(l0).select(seg, t60);
    }
    t60
}

/// Parameters of [`modal_ir`].
#[derive(Debug, Clone, Copy)]
pub struct ModalIr<'a, E> {
    /// Number of modes.
    pub modes: usize,
    /// Lowest mode frequency in Hz.
    pub low: E,
    /// Highest mode frequency in Hz (at most Nyquist).
    pub high: E,
    /// The T60 curve, as [`t60_at`] takes it.
    pub decay: &'a [(E, E)],
    /// Seed of mode 0. Mode `k` uses `seed + k`.
    pub seed: u64,
}

/// Writes a synthetic impulse response of random modes into `out`.
///
/// Mode `k` draws from its own stream (seeded `seed + k`, so the modes do not depend
/// on the vector width): a frequency log-uniform in `low...high`, a phase uniform in
/// one cycle, and a normal amplitude scaled by `sqrt(f / high) / sqrt(modes)`. Log
/// spacing puts `1 / f` modes per Hz and the `sqrt(f)` weight evens the expected power
/// spectrum out to flat, and the `1 / sqrt(modes)` keeps the expected energy independent
/// of the mode count. Each mode then rings ([`ModalBank::ringing`]) with the T60 the
/// curve gives at its frequency, so in any band the energy falls 60 dB per T60 of
/// that band.
///
/// # Panics
///
/// If `decay` is empty.
#[thermite::dispatch(V)]
pub fn modal_ir<V>(ir: &ModalIr<'_, V::Element>, sample_rate: V::Element, out: &mut [V::Element])
where
    V: RandomVector + TranscendentalMathWithPolicy,
    V::Element: DefaultRng,
{
    out.fill(V::Element::ZERO);
    let l = V::LANES;
    let fs = V::splat(sample_rate);
    let (low, high) = (V::splat(ir.low), V::splat(ir.high));
    let span = (high / low).ln();
    let scale = V::ONE / V::splat(V::Element::from_int(ir.modes.max(1) as thermite::LargeInt)).sqrt();
    let mut tile = [ModalBank::new(fs, low, V::ONE, V::ZERO); 4];
    let mut first = 0;
    while first < ir.modes {
        let mut k = 0;
        while k < 4 && first < ir.modes {
            let mut rng = Rng::<V>::seeded(ir.seed.wrapping_add(first as u64), l);
            let f = low * (distr::uniform::<V>(rng.next_word()) * span).exp();
            let phase = distr::uniform::<V>(rng.next_word());
            let (b1, b2) = (rng.next_word(), rng.next_word());
            let mut amp = distr::normal::<V>(b1, b2) * (f / high).sqrt() * scale;
            for i in (ir.modes - first).min(l)..l {
                amp = amp.insertv(i, V::Element::ZERO);
            }
            tile[k] = ModalBank::ringing(fs, f, t60_at(ir.decay, f), amp, phase);
            first += l;
            k += 1;
        }
        sum_banks::<V, DefaultAudioPolicy>(&mut tile[..k], &[], out);
    }
}
