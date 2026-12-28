//! Numerically controlled oscillator on an integer phase word.

use num_traits::NumCast;
use thermite::math::TranscendentalMathWithPolicy;
use thermite::math::policy::Policy;
use thermite::prelude::*;

use crate::node::Node;
use crate::policy::DefaultDspPolicy;

/// Bits in the phase word: the element width.
#[inline(always)]
const fn word_bits<V: GenericVector>() -> u32 {
    (8 * core::mem::size_of::<V::Element>()) as u32
}

/// `$2^{16}$` as a float.
#[inline(always)]
#[thermite::no_panic]
fn two_pow_16<V: FloatVector>() -> V {
    V::splat(<V::Element as FloatElement>::from_int(1 << 16))
}

/// `$2^W$` as a float, `W` the word width (exact in both widths).
#[inline(always)]
#[thermite::no_panic]
fn two_pow_w<V: FloatVector>() -> V {
    let p16 = two_pow_16::<V>();
    let p32 = p16 * p16;
    if const { word_bits::<V>() == 32 } { p32 } else { p32 * p32 }
}

/// The phase word as cycles in `[0, 1)`: its top mantissa-width bits, which convert
/// exactly.
#[inline(always)]
#[thermite::no_panic]
pub(super) fn word_to_cycles<V: FloatVectorWithBits>(w: V::Bits) -> V {
    let p16 = two_pow_16::<V>();
    if const { word_bits::<V>() == 32 } {
        // 2^-24 = 1 / (2^16 2^8).
        let p8 = V::splat(<V::Element as FloatElement>::from_int(1 << 8));
        w.shri::<8>().cast::<V>() / (p16 * p8)
    } else {
        // 2^-53 = 1 / (2^16 2^16 2^16 2^5).
        let p5 = V::splat(<V::Element as FloatElement>::from_int(1 << 5));
        w.shri::<11>().cast::<V>() / (p16 * p16 * p16 * p5)
    }
}

/// A word read as a signed number of cycles in `[-1/2, 1/2)`.
#[inline(always)]
#[thermite::no_panic]
pub(super) fn word_to_signed_cycles<V: FloatVectorWithBits>(w: V::Bits) -> V {
    w.into_bits::<V::SignedBits>().cast::<V>() / two_pow_w::<V>()
}

/// `cycles` (any value) as a phase word: rounded to the nearest `$2^{-W}$` and reduced
/// modulo one cycle.
#[inline(always)]
#[thermite::no_panic]
pub(super) fn cycles_to_word<V: FloatVectorWithBits>(cycles: V) -> V::Bits {
    let p = two_pow_w::<V>();
    // Exact: [-1/2, 1/2] after removing the nearest integer.
    let f = cycles - cycles.round();
    let s = (f * p).round();
    // +2^(W-1) is -2^(W-1) modulo 2^W, which fits the signed word.
    let s = s.cmp_ge(p * V::HALF).select(s - p, s);
    s.cast::<V::SignedBits>().into_bits::<V::Bits>()
}

/// The phase word increment for an exact rational frequency `num / den` cycles per
/// sample, `$\mathrm{round}(\text{num}\, 2^W / \text{den}) \bmod 2^W$`, for lanes of `V`
/// (`W` = 32 for `f32`, 64 for `f64`). Integer arithmetic throughout (128-bit), so the
/// word is the correctly rounded frequency. When `den` divides `$2^W$` it is exact.
///
/// # Panics
///
/// If `den` is zero.
// RULE ZERO: names `V` only for its word width; scalar 128-bit integer arithmetic.
pub fn ratio_word<V: FloatVectorWithBits>(num: i64, den: u64) -> <V::Bits as GenericVector>::Element
where
    <V::Bits as GenericVector>::Element: NumCast,
{
    assert!(den > 0, "zero denominator");
    let w = word_bits::<V>();
    let n = (num as i128) << w;
    let d = den as i128;
    // Round half up: floor(n / d + 1/2), without forming 2 n.
    let (q, r) = (n.div_euclid(d), n.rem_euclid(d));
    let q = if 2 * r >= d { q + 1 } else { q };
    let m = q.rem_euclid(1i128 << w) as u64;
    NumCast::from(m).expect("reduced below 2^W")
}

/// Numerically controlled oscillator: a wrapping integer phase word per lane (`u32` for
/// `f32` lanes, `u64` for `f64` lanes) advanced by an integer increment each sample.
///
/// The phase after `n` steps is exactly `$\phi_0 + n\,\Delta \bmod 2^W$`: the frequency
/// is quantized once, to `$2^{-W}$` cycles per sample, and never drifts (a float
/// accumulator rounds every step and its frequency error depends on the phase
/// magnitude). [`ratio_word`] gives the increment of a rational frequency exactly.
/// The outputs `$\cos 2\pi\phi$`, `$\sin 2\pi\phi$` use the top 24 (`f32`) or 53 (`f64`)
/// bits of the word.
///
/// As a [`Node`] it is a source: the input is ignored and the output is the cosine.
pub struct Nco<V: FloatVectorWithBits> {
    phase: V::Bits,
    inc: V::Bits,
    phase0: V::Bits,
}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits> Clone for Nco<V> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

impl<V: FloatVectorWithBits> Copy for Nco<V> {}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits> Nco<V> {
    /// An oscillator at `freq` cycles per sample (any value, reduced to one cycle) and
    /// initial `phase` in cycles, both rounded to the word.
    #[inline(always)]
    pub fn new(freq: V, phase: V) -> Self {
        Self::from_words(cycles_to_word(freq), cycles_to_word(phase))
    }

    /// An oscillator with phase increment `inc` and initial phase `phase`, in units of
    /// `$2^{-W}$` cycles.
    #[inline(always)]
    pub fn from_words(inc: V::Bits, phase: V::Bits) -> Self {
        Self { phase, inc, phase0: phase }
    }

    /// Sets the frequency in cycles per sample (rounded to the word), keeping the phase.
    #[inline(always)]
    pub fn set_frequency(&mut self, freq: V) {
        self.inc = cycles_to_word(freq);
    }

    /// Sets the phase increment word.
    #[inline(always)]
    pub fn set_increment(&mut self, inc: V::Bits) {
        self.inc = inc;
    }

    /// The phase increment word.
    #[inline(always)]
    pub fn increment(&self) -> V::Bits {
        self.inc
    }

    /// The frequency in cycles per sample, in `[-1/2, 1/2)`.
    #[inline(always)]
    pub fn frequency(&self) -> V {
        word_to_signed_cycles::<V>(self.inc)
    }

    /// The phase word.
    #[inline(always)]
    pub fn phase_word(&self) -> V::Bits {
        self.phase
    }

    /// The phase in cycles, in `[0, 1)`.
    #[inline(always)]
    pub fn phase(&self) -> V {
        word_to_cycles::<V>(self.phase)
    }

    /// Advances the phase by one increment.
    #[inline(always)]
    pub fn step(&mut self) {
        self.phase += self.inc;
    }

    /// Advances the phase by one increment plus `extra` cycles (rounded to the word):
    /// the control input of a loop.
    #[inline(always)]
    pub fn step_by(&mut self, extra: V) {
        self.phase += self.inc + cycles_to_word(extra);
    }

    /// Adds `cycles` to the phase (rounded to the word).
    #[inline(always)]
    pub fn adjust_phase(&mut self, cycles: V) {
        self.phase += cycles_to_word(cycles);
    }

    /// Back to the initial phase.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.phase = self.phase0;
    }
}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits + TranscendentalMathWithPolicy> Nco<V> {
    /// `$(\cos 2\pi\phi, \sin 2\pi\phi)$` at the current phase.
    #[inline(always)]
    pub fn cos_sin_p<P: Policy>(&self) -> (V, V) {
        let x = self.phase();
        // sin/cos(2 pi x) as sin/cos_pi(2 x): the doubling is exact.
        let (s, c) = (x + x).sincos_pi_p::<P>();
        (c, s)
    }

    /// The quadrature pair `$(\cos 2\pi\phi, \sin 2\pi\phi)$` at the current phase, then
    /// one step.
    #[inline(always)]
    pub fn tick_iq_p<P: Policy>(&mut self) -> (V, V) {
        let cs = self.cos_sin_p::<P>();
        self.step();
        cs
    }

    /// Mixes down: `$(re + j\,im)\, e^{-j 2\pi\phi}$` at the current phase, then one
    /// step. Shifts the spectrum by minus the oscillator frequency.
    #[inline(always)]
    pub fn mix_down_p<P: Policy>(&mut self, re: V, im: V) -> (V, V) {
        let (c, s) = self.tick_iq_p::<P>();
        (re.mul_adde(c, im * s), im.mul_adde(c, -(re * s)))
    }

    /// Mixes up: `$(re + j\,im)\, e^{+j 2\pi\phi}$` at the current phase, then one step.
    #[inline(always)]
    pub fn mix_up_p<P: Policy>(&mut self, re: V, im: V) -> (V, V) {
        let (c, s) = self.tick_iq_p::<P>();
        (re.mul_adde(c, -(im * s)), im.mul_adde(c, re * s))
    }

    /// [`cos_sin_p`](Self::cos_sin_p) under [`DefaultDspPolicy`].
    #[inline(always)]
    pub fn cos_sin(&self) -> (V, V) {
        self.cos_sin_p::<DefaultDspPolicy>()
    }

    /// [`tick_iq_p`](Self::tick_iq_p) under [`DefaultDspPolicy`].
    #[inline(always)]
    pub fn tick_iq(&mut self) -> (V, V) {
        self.tick_iq_p::<DefaultDspPolicy>()
    }

    /// [`mix_down_p`](Self::mix_down_p) under [`DefaultDspPolicy`].
    #[inline(always)]
    pub fn mix_down(&mut self, re: V, im: V) -> (V, V) {
        self.mix_down_p::<DefaultDspPolicy>(re, im)
    }

    /// [`mix_up_p`](Self::mix_up_p) under [`DefaultDspPolicy`].
    #[inline(always)]
    pub fn mix_up(&mut self, re: V, im: V) -> (V, V) {
        self.mix_up_p::<DefaultDspPolicy>(re, im)
    }
}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits + TranscendentalMathWithPolicy> Node<V> for Nco<V> {
    // The integer add is the recurrence. The sine and cosine are off the chain.
    const LATENCY: usize = 1;
    const FMA_OPS: usize = 14;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, _: V) -> V {
        self.tick_iq_p::<P>().0
    }

    #[inline(always)]
    fn reset(&mut self) {
        Nco::reset(self);
    }
}
