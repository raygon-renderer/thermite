//! Channel vocoder, one band per lane.

use thermite::math::TranscendentalMath;
use thermite::math::policy::Policy;
use thermite::prelude::*;

use thermite_dsp::filter::{Svf4, SvfCoefs};
use thermite_dsp::math::{count, flush_n};
use thermite_dsp::node::Node;

/// Channel vocoder (H. Dudley's analysis-synthesis bank): the modulator (a voice) is split
/// into bands whose envelopes set the gains of the same bands of the carrier (a synth).
///
/// Here the lanes are the bands, `B * LANES` of them, log-spaced from `lo` to `hi` Hz:
/// both inputs are scalars per sample, broadcast to every band, and the output is one
/// horizontal sum per sample. Each band is two identical unit-peak bandpass sections
/// ([`Svf4`]) on each signal. The envelope is a one-pole on the band's power with separate attack
/// and release coefficients, `$e \mathrel{+}= c (m^2 - e)$`, and the carrier band is
/// scaled by `$\sqrt{e}$` (amplitude follows the modulator's RMS). Bands whose power stays
/// under `gate` are muted.
#[derive(Debug, Clone, Copy)]
pub struct Vocoder<V, const B: usize> {
    modulator: [Svf4<V>; B],
    carrier: [Svf4<V>; B],
    env: [V; B],
    attack: V,
    release: V,
    /// Power below which a band is muted (`0` disables the gate).
    pub gate: V,
    /// Output gain.
    pub gain: V,
}

#[thermite::no_panic_all]
impl<V: TranscendentalMath, const B: usize> Vocoder<V, B> {
    /// `B * LANES` bands log-spaced on `lo...hi` Hz (centers), each of quality `q`, with
    /// envelope attack and release time constants `attack` and `release` seconds.
    #[inline(always)]
    pub fn new(sample_rate: V::Element, lo: V::Element, hi: V::Element, q: V::Element, attack: V::Element, release: V::Element) -> Self {
        let fs = V::splat(sample_rate);
        let n = B * V::LANES;
        let ratio = V::splat(hi / lo);
        let step = if n > 1 { V::ONE / count::<V>(n - 1) } else { V::ZERO };
        let section = Self::section(fs, V::splat(lo), V::splat(q));
        let mut modulator = [Svf4::new(section, section); B];
        let mut b = 0;
        while b < B {
            let index = count::<V>(b * V::LANES) + V::indexed();
            let c = Self::section(fs, V::splat(lo) * ratio.powf(index * step), V::splat(q));
            modulator[b] = Svf4::new(c, c);
            b += 1;
        }
        Self {
            carrier: modulator,
            modulator,
            env: [V::ZERO; B],
            attack: -(-(V::ONE / (V::splat(attack) * fs))).exp_m1(),
            release: -(-(V::ONE / (V::splat(release) * fs))).exp_m1(),
            gate: V::ZERO,
            gain: V::ONE,
        }
    }

    /// Unit-peak second-order bandpass.
    #[inline(always)]
    fn section(fs: V, center: V, q: V) -> SvfCoefs<V> {
        let mut c = SvfCoefs::bandpass_v(fs, center, q);
        c.m1 = c.k;
        c
    }

    /// The `q` that makes adjacent sections of `bands` log-spaced over `lo...hi` cross at
    /// their -3 dB points (one band per step of ratio `r`): `$\sqrt{r} / (r - 1)$`. The
    /// two-section bands then cross at -6 dB.
    #[inline(always)]
    pub fn q_for(lo: V::Element, hi: V::Element, bands: usize) -> V {
        let r = V::splat(hi / lo).powf(V::ONE / count::<V>(bands.max(2) - 1));
        r.sqrt() / (r - V::ONE)
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector + IntoVector<V>, const B: usize> Vocoder<V, B> {
    /// One sample of modulator `m` and carrier `c` per output sample.
    #[inline(always)]
    pub fn tick_p<P: Policy>(&mut self, m: V::Element, c: V::Element) -> V::Element {
        let (mv, cv) = (V::splat(m), V::splat(c));
        let mut acc = V::ZERO;
        thermite::__unroll_small!(const for b < B {
            let mb = self.modulator[b].tick_p::<P>(mv);
            let p = mb * mb;
            let d = p - self.env[b];
            self.env[b] = d.mul_adde(d.cmp_gt(V::ZERO).select(self.attack, self.release), self.env[b]);
            let amp = self.env[b].cmp_gt(self.gate).select(self.env[b].sqrt(), V::ZERO);
            acc = self.carrier[b].tick_p::<P>(cv).mul_adde(amp, acc);
        });
        self.env = flush_n::<V, P, B>(self.env);
        (acc * self.gain).sum_elements()
    }

    /// Clears every band.
    #[inline(always)]
    pub fn reset(&mut self) {
        thermite::__unroll_small!(const for b < B {
            Node::reset(&mut self.modulator[b]);
            Node::reset(&mut self.carrier[b]);
        });
        self.env = [V::ZERO; B];
    }
}
