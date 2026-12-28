//! Discrete summation formula oscillator.

use thermite::const_splat;
use thermite::math::TranscendentalMathWithPolicy;
use thermite::math::policy::Policy;
use thermite::prelude::*;

use thermite_dsp::node::Node;

/// Band-limited oscillator from Moorer's discrete summation formula ("The Synthesis of
/// Complex Audio Spectra by Means of Discrete Summation Formulae", 1976): the sum of the
/// `n + 1` partials `r^i sin(f + i d)`, `i = 0..=n`,
///
/// ```math
/// \frac{\sin f - r \sin(f - d) - r^{n+1} \left(\sin(f + (n+1) d) - r \sin(f + n d)\right)}{1 + r^2 - 2 r \cos d}
/// ```
///
/// with `f = 2 pi phase`, `d = spacing f` and `n = floor((22050 / hz - 1) / spacing)`,
/// which puts the highest partial, `hz (1 + n spacing)`, at or below 22050 Hz (fixed, the
/// Nyquist frequency at 44.1 kHz). `n` stays within `0...2^20`, so 0 Hz holds a steady
/// value. The input is the frequency in Hz per lane. `spacing` 1 is saw-like, 2
/// square-like.
///
/// Unlike [`Sine`](thermite_dsp::oscillator::Sine), the phase advances before the output.
/// The three angles `f`, `d` and `f + n d` each take one `sincos`, and the other
/// two sines follow by the angle-sum identities.
#[derive(Debug, Clone, Copy)]
pub struct Dsf<V> {
    phase: V,
    sample_duration: V,
    /// Partial spacing in multiples of the frequency. Whole numbers only: the partials'
    /// angle is a multiple of the wrapped phase, so a fractional spacing jumps (clicks) at
    /// every period.
    pub spacing: V,
    roughness: V,
    phase0: V,
}

#[thermite::no_panic_all]
impl<V: FloatVector> Dsf<V> {
    /// An oscillator at initial `phase` (cycles) with partial `spacing` and `roughness`
    /// (see [`set_roughness`](Self::set_roughness)).
    #[inline(always)]
    pub fn new(sample_rate: V, phase: V, spacing: V, roughness: V) -> Self {
        let mut dsf = Self {
            phase,
            sample_duration: V::ONE / sample_rate,
            spacing,
            roughness: V::ZERO,
            phase0: phase,
        };
        dsf.set_roughness(roughness);
        dsf
    }

    /// Relative amplitude of successive partials, clamped to 0.0001...0.9999.
    #[inline(always)]
    pub fn set_roughness(&mut self, roughness: V) {
        let lo: V = const_splat!(ratio <V::Element>: 1 / 10000);
        let hi: V = const_splat!(ratio <V::Element>: 9999 / 10000);
        self.roughness = roughness.max(lo).min(hi);
    }

    /// The clamped roughness.
    #[inline(always)]
    pub fn roughness(&self) -> V {
        self.roughness
    }
}

#[thermite::no_panic_all]
impl<V: TranscendentalMathWithPolicy> Node<V> for Dsf<V> {
    // phase -> add, floor, sub.
    const LATENCY: usize = 9;
    const FMA_OPS: usize = 60;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, hz: V) -> V {
        let next = hz.mul_adde(self.sample_duration, self.phase);
        let phase = next - next.floor();
        self.phase = phase;
        let nyquist: V = const_splat!(int <V::Element>: 22050);
        // Partials past 2^20 are inaudible at any roughness (0.9999^(2^20) is e^-105).
        let most: V = const_splat!(int <V::Element>: 1_048_576);
        let n = ((nyquist / hz - V::ONE) / self.spacing).floor().max(V::ZERO).min(most);
        let r = self.roughness;

        // Angles in half-turns for sincos_pi: f = 2 pi phase, d = spacing f.
        let f = phase + phase;
        let d = f * self.spacing;
        let (sf, cf) = f.sincos_pi_p::<P>();
        let (sd, cd) = d.sincos_pi_p::<P>();
        let (sn, cn) = n.mul_adde(d, f).sincos_pi_p::<P>();
        let s_minus = sf.mul_sube(cd, cf * sd);
        let s_plus = sn.mul_adde(cd, cn * sd);
        let rn1 = r.powf_p::<P>(n + V::ONE);
        let num = r.nmul_adde(s_minus, sf) - rn1 * r.nmul_adde(sn, s_plus);
        let den = r.mul_adde(r, V::ONE) - (r + r) * cd;
        num / den
    }

    #[inline(always)]
    fn reset(&mut self) {
        self.phase = self.phase0;
    }
}
