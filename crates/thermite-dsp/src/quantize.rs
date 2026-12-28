//! Requantization: uniform quantizers, TPDF dither, error-feedback noise shaping and
//! sigma-delta modulation, per lane.
//!
//! With triangular (TPDF) dither of peak-to-peak width `$2\Delta$` (the sum of two
//! independent uniform `$\pm\Delta/2$` values) added before rounding to the step
//! `$\Delta$`, the first two moments of the total error are independent of the signal: mean
//! 0 and variance `$\Delta^2 / 4$` (S. P. Lipshitz, R. A. Wannamaker and J. Vanderkooy,
//! "Quantization and dither: a theoretical survey", J. Audio Eng. Soc. 40(5), 1992).
//! Rectangular dither leaves the error power signal-dependent. No dither leaves it a
//! deterministic function of the signal (distortion).
//!
//! Error feedback shapes the requantization error `e` (the quantizer output minus its
//! input) by a noise transfer function `$\mathrm{NTF}(z) = 1 + \sum_{k=1}^{K} c_k z^{-k}$`:
//! the quantizer sees `$v_n = x_n + \sum_k c_k e_{n-k}$`, so the output is `$y = x +
//! \mathrm{NTF} \cdot e$`. Dither added inside the loop is shaped with `e`. A sigma-delta
//! modulator of order `L` is the case `$\mathrm{NTF} = (1 - z^{-1})^L$`: with oversampling
//! ratio `R` and a white error of variance `$\sigma^2$`, the noise left in the band below
//! `$f_s / 2R$` is about `$\sigma^2 \pi^{2L} / ((2L+1) R^{2L+1})$`.

use thermite::math::policy::Policy;
use thermite::prelude::*;
use thermite_rng::distr::{self, RandomVector};

use crate::node::Node;
use crate::random::{Rng, SeedLanes, WordRng};

/// `$\Delta \cdot \mathrm{round}(x / \Delta)$` per lane (ties to even).
#[inline(always)]
#[thermite::no_panic]
pub fn quantize<V: FloatVector>(x: V, step: V) -> V {
    let q = x / step;
    // Beyond 1 / EPSILON every float is already an integer multiple.
    let exact = V::ONE / V::splat(<V::Element as thermite::math::FloatConsts>::EPSILON);
    q.abs().cmp_lt(exact).select(q.round() * step, x)
}

/// TPDF dither of the quantizer step `step` per lane: the sum of two independent uniform
/// values in `$\pm\Delta/2$`, triangular on `$\pm\Delta$`.
#[derive(Debug, Clone)]
pub struct Tpdf<V: RandomVector, G = Rng<V>> {
    rng: G,
    rng0: G,
    half: V,
}

#[thermite::no_panic_all]
impl<V: RandomVector, G: WordRng<V::Bits>> Tpdf<V, G> {
    /// Dither for step `step`, from `rng`.
    #[inline(always)]
    pub fn new(step: V, rng: G) -> Self {
        Self {
            rng0: rng.clone(),
            rng,
            half: step * V::HALF,
        }
    }

    /// Back to the generator it was built with.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.rng = self.rng0.clone();
    }

    /// Lane `i` seeded from `seed + i`.
    #[inline(always)]
    pub fn seeded(step: V, seed: u64) -> Self
    where
        G: SeedLanes,
    {
        Self::new(step, G::seeded(seed, V::LANES))
    }

    /// The next dither value per lane.
    #[inline(always)]
    pub fn sample(&mut self) -> V {
        let a = distr::uniform_pm1::<V>(self.rng.next_word());
        let b = distr::uniform_pm1::<V>(self.rng.next_word());
        (a + b) * self.half
    }
}

/// Requantization to `step` with error-feedback noise shaping by `$\mathrm{NTF}(z) = 1 +
/// \sum_k c_k z^{-k}$` (`K` coefficients) and optional TPDF dither inside the loop, per
/// lane. With no coefficients (`K = 0`) it is plain (dithered) requantization.
#[derive(Debug, Clone)]
pub struct NoiseShaper<V: RandomVector, const K: usize, G = Rng<V>> {
    step: V,
    inv_step: V,
    c: [V; K],
    err: [V; K],
    dither: Option<Tpdf<V, G>>,
    levels: Option<V>,
}

#[thermite::no_panic_all]
impl<V: RandomVector, const K: usize, G: WordRng<V::Bits>> NoiseShaper<V, K, G> {
    /// A shaper to `step` with NTF coefficients `c` (`c[k]` multiplies `$z^{-(k+1)}$`) and
    /// `dither` (or none).
    #[inline(always)]
    pub fn new(step: V, c: [V; K], dither: Option<Tpdf<V, G>>) -> Self {
        Self {
            step,
            inv_step: V::ONE / step,
            c,
            err: [V::ZERO; K],
            dither,
            levels: None,
        }
    }

    /// Limits the output to `$\pm$` `max` (a saturating mid-tread quantizer: `step = max`
    /// gives the 3 levels `{-max, 0, max}`, and no 2-level mid-rise quantizer is provided):
    /// the error then includes the overload.
    #[inline(always)]
    pub fn with_limit(mut self, max: V) -> Self {
        self.levels = Some(max);
        self
    }
}

#[thermite::no_panic_all]
impl<V: RandomVector, const K: usize, G: WordRng<V::Bits>> Node<V> for NoiseShaper<V, K, G> {
    const LATENCY: usize = 4 * K + 4;
    const FMA_OPS: usize = K + 2;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        let mut v = x;
        let mut k = 0;
        while k < K {
            v = self.c[k].mul_adde(self.err[k], v);
            k += 1;
        }
        let d = self.dither.as_mut().map_or(V::ZERO, |t| t.sample());
        // Below Best: multiply by the cached reciprocal (exact for power-of-two steps,
        // otherwise a value within one rounding of a tie may land on the other level).
        let mut y = if crate::policy::accurate::<P>() {
            quantize(v + d, self.step)
        } else {
            ((v + d) * self.inv_step).round() * self.step
        };
        if let Some(max) = self.levels {
            y = y.max(-max).min(max);
        }
        let mut k = K;
        while k > 1 {
            self.err[k - 1] = self.err[k - 2];
            k -= 1;
        }
        if K > 0 {
            self.err[0] = y - v;
        }
        y
    }

    /// Clears the error history and returns the dither to where construction left it.
    #[inline(always)]
    fn reset(&mut self) {
        self.err = [V::ZERO; K];
        if let Some(t) = &mut self.dither {
            t.reset();
        }
    }
}

/// The NTF coefficients of an order-`K` sigma-delta modulator, `$(1 - z^{-1})^K$` without
/// its leading 1: `$c_k = (-1)^k \binom{K}{k}$`.
#[inline(always)]
#[thermite::no_panic]
pub fn sigma_delta_ntf<V: FloatVector, const K: usize>() -> [V; K] {
    let mut c = [V::ZERO; K];
    let mut b = V::ONE;
    let mut k = 0;
    while k < K {
        // C(K, k + 1) = C(K, k) (K - k) / (k + 1).
        let num = V::splat(<V::Element as FloatElement>::from_int((K - k) as thermite::LargeInt));
        let den = V::splat(<V::Element as FloatElement>::from_int((k + 1) as thermite::LargeInt));
        b = b * num / den;
        c[k] = if k % 2 == 0 { -b } else { b };
        k += 1;
    }
    c
}
