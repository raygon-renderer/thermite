//! Allpass-chain phaser.

use thermite::math::TranscendentalMathWithPolicy;
use thermite::math::policy::{DefaultPolicy, Policy};

use super::{Lfo, LfoShape};
use thermite_dsp::math::{count, flush, flush_n};
use thermite_dsp::node::Node;

/// Phaser: `N` first-order allpasses `$\frac{g + z^{-1}}{1 + g z^{-1}}$` in series with
/// global feedback, mixed with the dry signal so the chain's phase turns into notches
/// (J. O. Smith, "Physical Audio Signal Processing", "Phasing with First-Order Allpass
/// Filters").
///
/// Stage `i`'s break frequency (where it shifts the phase by 90 degrees) is `$f\,
/// s^i$`, with `f` swept exponentially between `min_hz` and `max_hz` by the LFO and `s`
/// the stage spread (1 for the classic identical stages). Its coefficient is the bilinear
/// map `$g = \frac{\tan(\pi f_b / f_s) - 1}{\tan(\pi f_b / f_s) + 1}$`, which puts the 90
/// degrees exactly at `f_b` (held to at most `0.49 f_s`). Coefficients are recomputed every `refresh` samples and
/// ramped linearly in between, so the sweep is smooth and costs `N` tangents per refresh.
///
/// The output is `$(1 - m) x + m a$`, `a` the chain output: `m = 1/2` gives complete
/// notches wherever the chain's phase is an odd multiple of pi, about `N / 2` of them.
#[derive(Debug, Clone, Copy)]
pub struct Phaser<V, const N: usize> {
    lfo: Lfo<V>,
    /// Lowest swept break frequency, Hz.
    pub min_hz: V,
    /// Highest swept break frequency, Hz.
    pub max_hz: V,
    /// Ratio between successive stages' break frequencies.
    pub spread: V,
    /// Feedback from the chain output to its input (`|f| < 1`).
    pub feedback: V,
    /// Wet share `m` of the output.
    pub mix: V,
    sample_rate: V,
    g: [V; N],
    dg: [V; N],
    s: [V; N],
    last: V,
    refresh: usize,
    count: usize,
}

#[thermite::no_panic_all]
impl<V: TranscendentalMathWithPolicy, const N: usize> Phaser<V, N> {
    /// A phaser sweeping `min_hz...max_hz` at `rate` Hz (LFO starting at `phase` cycles),
    /// recomputing coefficients every `refresh` samples.
    ///
    /// # Panics
    ///
    /// If `refresh` is 0.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    #[may_panic]
    pub fn new(
        sample_rate: V,
        rate: V,
        phase: V,
        shape: LfoShape,
        min_hz: V,
        max_hz: V,
        feedback: V,
        mix: V,
        refresh: usize,
    ) -> Self {
        assert!(refresh > 0, "refresh at least every sample");
        let mut p = Self {
            // The LFO steps once per refresh.
            lfo: Lfo::new(sample_rate / count::<V>(refresh), rate, phase, shape),
            min_hz,
            max_hz,
            spread: V::ONE,
            feedback,
            mix,
            sample_rate,
            g: [V::ZERO; N],
            dg: [V::ZERO; N],
            s: [V::ZERO; N],
            last: V::ZERO,
            refresh,
            count: 0,
        };
        p.g = p.targets(p.lfo.shape_at::<DefaultPolicy>(phase));
        p
    }

    /// The coefficients at LFO value `l` (-1...1).
    #[inline(always)]
    fn targets(&self, l: V) -> [V; N] {
        let u = l.mul_adde(V::HALF, V::HALF);
        let mut f = self.min_hz * ((self.max_hz / self.min_hz).log2_p::<DefaultPolicy>() * u).exp2_p::<DefaultPolicy>();
        // Past Nyquist the tangent is negative and the allpass unstable.
        let top = self.sample_rate * thermite::const_splat!(ratio <V::Element>: 49 / 100);
        let mut g = [V::ZERO; N];
        thermite::__unroll_small!(const for i < N {
            let t = (V::PI * f.min(top) / self.sample_rate).tan_p::<DefaultPolicy>();
            g[i] = (t - V::ONE) / (t + V::ONE);
            f *= self.spread;
        });
        g
    }

    /// The current coefficient of stage `i`.
    #[inline(always)]
    pub fn coefficient(&self, i: usize) -> V {
        self.g[i]
    }
}

#[thermite::no_panic_all]
impl<V: TranscendentalMathWithPolicy, const N: usize> Node<V> for Phaser<V, N> {
    // Feedback around the whole chain: N FMA pairs.
    const LATENCY: usize = 8 * N + 4;
    const FMA_OPS: usize = 3 * N + 4;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        if self.count == 0 {
            let phase = self.lfo.advance();
            let target = self.targets(self.lfo.shape_at::<P>(phase));
            let inv = V::ONE / count::<V>(self.refresh);
            thermite::__unroll_small!(const for i < N {
                self.dg[i] = (target[i] - self.g[i]) * inv;
            });
        }
        self.count = if self.count + 1 == self.refresh { 0 } else { self.count + 1 };

        let mut a = self.feedback.mul_adde(self.last, x);
        thermite::__unroll_small!(const for i < N {
            let g = self.g[i] + self.dg[i];
            self.g[i] = g;
            // Transposed direct form: y = g a + s, s = a - g y.
            let y = g.mul_adde(a, self.s[i]);
            self.s[i] = g.nmul_adde(y, a);
            a = y;
        });
        self.s = flush_n::<V, P, N>(self.s);
        self.last = flush::<V, P>(a);
        self.mix.mul_adde(a - x, x)
    }

    #[inline(always)]
    fn reset(&mut self) {
        self.s = [V::ZERO; N];
        self.last = V::ZERO;
        self.lfo.reset();
        self.count = 0;
        let phase = self.lfo.phase0;
        self.g = self.targets(self.lfo.shape_at::<DefaultPolicy>(phase));
    }
}
