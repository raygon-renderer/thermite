//! Huovilainen's nonlinear Moog ladder.

use thermite::const_splat;
use thermite::math::policy::Policy;
use thermite::math::{TranscendentalMath, TranscendentalMathWithPolicy};
use thermite::prelude::*;

use thermite_dsp::math::flush_n;
use thermite_dsp::node::Node;

/// Nonlinear Moog ladder after A. Huovilainen, "Non-linear digital implementation of the
/// Moog ladder filter" (DAFx 2004): four one-pole stages, each the Euler step of the
/// transistor-pair equation `$\dot V = \frac{I}{C}(\tanh V_{in} - \tanh V)$` (eq. 10), with
/// resonant feedback `4 r` from the last stage taken through a half-sample delay (the
/// mean of the last two outputs), the whole run at twice the sample rate.
///
/// One sample runs two passes of
///
/// ```math
/// y_a \mathrel{+}= t\,[\tanh(\theta (x - 4 r a\, d)) - W_a], \quad
/// y_k \mathrel{+}= t\,[W_{k-1} - W_k], \quad W = \tanh(\theta y),
/// ```
///
/// `d` the half-sample-delayed output, `$t = (1 - e^{-2 \pi f_c c / (2 f_s)}) / \theta$`
/// and `theta` the drive (how hard the stages saturate for unit-level signals). The
/// cutoff and resonance corrections `c` and `a` are V. Lazzarini's cubic and quadratic
/// fits in `f_c / f_s`. At small levels the DC gain is `1 / (1 + 4 r a)`, and `r` near
/// 1 self-oscillates.
#[derive(Debug, Clone, Copy)]
pub struct Huovilainen<V> {
    /// `1 - e^(..)`, the step before the division by the drive.
    gain: V,
    /// `gain / drive`.
    tune: V,
    res_quad: V,
    drive: V,
    stage: [V; 4],
    w: [V; 3],
    d4: V,
    d5: V,
}

#[thermite::no_panic_all]
impl<V: TranscendentalMath> Huovilainen<V> {
    /// A ladder at `cutoff` Hz, resonance `r` (0...1) and drive `drive` (`> 0`).
    #[inline(always)]
    pub fn new(sample_rate: V, cutoff: V, r: V, drive: V) -> Self {
        let mut f = Self {
            gain: V::ZERO,
            tune: V::ZERO,
            res_quad: V::ZERO,
            drive,
            stage: [V::ZERO; 4],
            w: [V::ZERO; 3],
            d4: V::ZERO,
            d5: V::ZERO,
        };
        f.set_params(sample_rate, cutoff, r);
        f
    }

    /// Retunes, keeping the state (and the current drive).
    #[inline(always)]
    pub fn set_params(&mut self, sample_rate: V, cutoff: V, r: V) {
        let fc = cutoff / sample_rate;
        let fcr = fc
            .mul_adde(const_splat!(ratio <V::Element>: 18730 / 10000), const_splat!(ratio <V::Element>: 4955 / 10000))
            .mul_adde(fc, const_splat!(ratio <V::Element>: -6490 / 10000))
            .mul_adde(fc, const_splat!(ratio <V::Element>: 9988 / 10000));
        let acr = fc
            .mul_adde(const_splat!(ratio <V::Element>: -39364 / 10000), const_splat!(ratio <V::Element>: 18409 / 10000))
            .mul_adde(fc, const_splat!(ratio <V::Element>: 9968 / 10000));
        // f = fc / 2: the core runs at twice the rate.
        self.gain = -(-(V::PI * fc * fcr)).exp_m1();
        self.tune = self.gain / self.drive;
        self.res_quad = (V::TWO + V::TWO) * r * acr;
    }

    /// The drive `theta`: the input scale into the stage nonlinearities.
    #[inline(always)]
    pub fn drive(&self) -> V {
        self.drive
    }

    /// Sets the drive (`> 0`), keeping the cutoff, the resonance and the state.
    #[inline(always)]
    pub fn set_drive(&mut self, drive: V) {
        self.drive = drive;
        self.tune = self.gain / drive;
    }

    /// The small-signal DC gain `1 / (1 + 4 r a)`.
    #[inline(always)]
    pub fn dc_gain(&self) -> V {
        V::ONE / (V::ONE + self.res_quad)
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> Huovilainen<V> {
    /// Clears the state.
    #[inline(always)]
    pub fn reset(&mut self) {
        (self.stage, self.w, self.d4, self.d5) = ([V::ZERO; 4], [V::ZERO; 3], V::ZERO, V::ZERO);
    }
}

#[thermite::no_panic_all]
impl<V: TranscendentalMathWithPolicy> Node<V> for Huovilainen<V> {
    // Two passes of a four-stage chain, each stage through a tanh.
    const LATENCY: usize = 200;
    const FMA_OPS: usize = 130;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        let (t, th) = (self.tune, self.drive);
        let mut pass = 0;
        while pass < 2 {
            let input = self.res_quad.nmul_adde(self.d5, x);
            let s0 = t.mul_adde((input * th).tanh_p::<P>() - self.w[0], self.stage[0]);
            let w0 = (s0 * th).tanh_p::<P>();
            let s1 = t.mul_adde(w0 - self.w[1], self.stage[1]);
            let w1 = (s1 * th).tanh_p::<P>();
            let s2 = t.mul_adde(w1 - self.w[2], self.stage[2]);
            let w2 = (s2 * th).tanh_p::<P>();
            let s3 = t.mul_adde(w2 - (self.stage[3] * th).tanh_p::<P>(), self.stage[3]);
            self.stage = flush_n::<V, P, 4>([s0, s1, s2, s3]);
            self.w = [w0, w1, w2];
            self.d5 = (s3 + self.d4) * V::HALF;
            self.d4 = s3;
            pass += 1;
        }
        self.d5
    }

    #[inline(always)]
    fn reset(&mut self) {
        Huovilainen::reset(self);
    }
}
