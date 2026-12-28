//! Waveshapers plus saturation building blocks. All are memoryless except
//! [`Adaptive`] and [`Emphasis`].
//!
//! fundsp's shapes take one scalar parameter for the whole node. Here it is a vector,
//! so each lane can shape differently.
//!
//! Saturation building blocks, each composable with the others and with any [`Node`]:
//! - [`Algebraic`], [`AlgebraicEven`]: the odd algebraic sigmoid and a bounded even
//!   curve built from it.
//! - [`Asymmetric`]: a different drive on each half-wave, unit gain for small signals.
//! - [`OddEven`]: an odd shaper plus a scaled even one (even harmonics, and DC).
//! - [`Driven`]: drive into a shaper and back out, so only the curvature changes with
//!   the drive (or with a drive modulated every sample).
//! - [`Emphasis`]: a shelf before the shaper and its exact inverse after it, so the
//!   saturation depends on frequency while small signals pass unchanged.

use thermite::const_splat;
use thermite::math::policy::Policy;
use thermite::math::{TranscendentalMath, TranscendentalMathWithPolicy};
use thermite::prelude::*;
use thermite_special::RealSpecialMathWithPolicy;

use crate::dynamics::smoothing_pair;
use thermite_dsp::filter::Svf;
use thermite::math::RealMath;
use thermite_dsp::node::Node;

/// Hard clip to -1...1 after a gain of `hardness`: `clamp(x h, -1, 1)`.
#[derive(Debug, Clone, Copy)]
pub struct Clip<V>(pub V);

#[thermite::no_panic_all]
impl<V: FloatVector> Node<V> for Clip<V> {
    const LATENCY: usize = 0;
    const FMA_OPS: usize = 1;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        (x * self.0).max(-V::ONE).min(V::ONE)
    }

    #[inline(always)]
    fn reset(&mut self) {}
}

/// Clip to `lo...hi`.
#[derive(Debug, Clone, Copy)]
pub struct ClipTo<V> {
    /// Lower bound per lane.
    pub lo: V,
    /// Upper bound per lane.
    pub hi: V,
}

#[thermite::no_panic_all]
impl<V: FloatVector> Node<V> for ClipTo<V> {
    const LATENCY: usize = 0;
    const FMA_OPS: usize = 1;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        x.max(self.lo).min(self.hi)
    }

    #[inline(always)]
    fn reset(&mut self) {}
}

/// `tanh(x h)`.
#[derive(Debug, Clone, Copy)]
pub struct Tanh<V>(pub V);

#[thermite::no_panic_all]
impl<V: TranscendentalMathWithPolicy> Node<V> for Tanh<V> {
    const LATENCY: usize = 0;
    const FMA_OPS: usize = 12;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        (x * self.0).tanh_p::<P>()
    }

    #[inline(always)]
    fn reset(&mut self) {}
}

/// `atan(x h pi / 2) 2 / pi`: squashes to -1...1 with unit slope at 0 for `h = 1`.
#[derive(Debug, Clone, Copy)]
pub struct Atan<V>(pub V);

#[thermite::no_panic_all]
impl<V: TranscendentalMathWithPolicy> Node<V> for Atan<V> {
    const LATENCY: usize = 0;
    const FMA_OPS: usize = 12;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        (x * (self.0 * V::FRAC_PI_2)).atan_p::<P>() * V::FRAC_2_PI
    }

    #[inline(always)]
    fn reset(&mut self) {}
}

/// Softsign with hardness `h`: `x h / (1 + |x| h)`.
#[derive(Debug, Clone, Copy)]
pub struct Softsign<V>(pub V);

#[thermite::no_panic_all]
impl<V: FloatVector> Node<V> for Softsign<V> {
    const LATENCY: usize = 0;
    const FMA_OPS: usize = 3;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        x * self.0 / x.abs().mul_adde(self.0, V::ONE)
    }

    #[inline(always)]
    fn reset(&mut self) {}
}

/// Quantizes to `levels` steps per unit: `round(x n) / n` (ties to even).
#[derive(Debug, Clone, Copy)]
pub struct Crush<V>(pub V);

#[thermite::no_panic_all]
impl<V: FloatVector> Node<V> for Crush<V> {
    const LATENCY: usize = 0;
    const FMA_OPS: usize = 2;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        (x * self.0).round() / self.0
    }

    #[inline(always)]
    fn reset(&mut self) {}
}

/// Smooth staircase with `levels` steps per unit: `(floor(x n) + smooth9(frac(x n))) / n`.
#[derive(Debug, Clone, Copy)]
pub struct SoftCrush<V>(pub V);

#[thermite::no_panic_all]
impl<V: RealMath> Node<V> for SoftCrush<V> {
    const LATENCY: usize = 0;
    const FMA_OPS: usize = 10;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        let x = x * self.0;
        let y = x.floor();
        (y + (x - y).smoothstep::<5>(None)) / self.0
    }

    #[inline(always)]
    fn reset(&mut self) {}
}

/// Normalizes the input by its running RMS before shaping:
/// `s = c s + (1 - c)(1e-6 + x^2)`, `out = inner(x / sqrt(s))`, `c = 0.5^(1 / (timescale
/// sample_rate))`, updated as `s += (1 - c)(1e-6 + x^2 - s)`.
#[derive(Debug, Clone, Copy)]
pub struct Adaptive<V, S> {
    inner: S,
    rsmoothing: V,
    state: V,
}

#[thermite::no_panic_all]
impl<V: TranscendentalMath, S> Adaptive<V, S> {
    /// Adapts over `timescale` seconds.
    #[inline(always)]
    pub fn new(sample_rate: V, timescale: V, inner: S) -> Self {
        let rsmoothing = smoothing_pair(sample_rate, timescale).1;
        Self {
            inner,
            rsmoothing,
            state: const_splat!(ratio <V::Element>: 1 / 1000),
        }
    }
}

impl<V: FloatVector, S: Node<V>> Node<V> for Adaptive<V, S> {
    const LATENCY: usize = 7;
    const FMA_OPS: usize = S::FMA_OPS + 4;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        let floor: V = const_splat!(ratio <V::Element>: 1 / 1000000);
        self.state = self.rsmoothing.mul_adde(x.mul_adde(x, floor) - self.state, self.state);
        self.inner.tick_p::<P>(x / self.state.sqrt())
    }

    /// Resets the running level to 1e-3 (as fundsp) and resets the inner shaper.
    #[inline(always)]
    fn reset(&mut self) {
        self.state = const_splat!(ratio <V::Element>: 1 / 1000);
        self.inner.reset();
    }
}

/// Algebraic sigmoid with hardness `h`: `$\frac{x h}{\sqrt{1 + (x h)^2}}$`.
///
/// Odd, unit slope at 0 for `h = 1`, and bounded by 1, like [`Tanh`], but it approaches
/// the bound algebraically (`$1 - 1 / (2 u^2)$`) rather than exponentially, so the knee
/// is wider. Costs a square root and a division.
#[derive(Debug, Clone, Copy)]
pub struct Algebraic<V>(pub V);

#[thermite::no_panic_all]
impl<V: RealSpecialMathWithPolicy> Node<V> for Algebraic<V> {
    const LATENCY: usize = 0;
    const FMA_OPS: usize = 3;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        (x * self.0).algebraic_sigmoid_n_p::<P, 2>()
    }

    #[inline(always)]
    fn reset(&mut self) {}
}

/// Bounded even curve with hardness `h`: `$\frac{u^2}{\sqrt{1 + u^4}}$`, `u = x h`.
///
/// The [`Algebraic`] sigmoid of `u^2`: 0 at 0, `u^2` for small inputs (pure second
/// harmonic plus DC on a sine), saturating at 1. On its own it rectifies. Mix it into an
/// odd shaper with [`OddEven`] and remove the DC it adds downstream (for example
/// [`FirstOrder::dcblock`](thermite_dsp::filter::FirstOrder::dcblock)).
#[derive(Debug, Clone, Copy)]
pub struct AlgebraicEven<V>(pub V);

#[thermite::no_panic_all]
impl<V: RealSpecialMathWithPolicy> Node<V> for AlgebraicEven<V> {
    const LATENCY: usize = 0;
    const FMA_OPS: usize = 4;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        let u = x * self.0;
        (u * u).algebraic_sigmoid_n_p::<P, 2>()
    }

    #[inline(always)]
    fn reset(&mut self) {}
}

/// A different drive on each half-wave: `$\frac{S(k x)}{k}$` with `k = pos` for `x > 0`
/// and `k = neg` otherwise.
///
/// For an inner shaper with unit slope at 0, small signals pass at unit gain on both
/// sides and the curve stays continuous with a continuous slope at 0. Only the level at
/// which each half-wave bends differs. A larger `k` bends that half earlier. The
/// mismatch adds even harmonics and DC that grow with level, so (unlike [`OddEven`])
/// quiet passages stay clean.
#[derive(Debug, Clone, Copy)]
pub struct Asymmetric<V, S> {
    /// The shaper both half-waves go through.
    pub inner: S,
    pos: V,
    neg: V,
    inv_pos: V,
    inv_neg: V,
}

#[thermite::no_panic_all]
impl<V: FloatVector, S> Asymmetric<V, S> {
    /// Drives `pos` on positive and `neg` on negative half-waves (both `> 0`).
    #[inline(always)]
    pub fn new(inner: S, pos: V, neg: V) -> Self {
        Self {
            inner,
            pos,
            neg,
            inv_pos: V::ONE / pos,
            inv_neg: V::ONE / neg,
        }
    }

    /// Changes both drives, keeping the inner shaper's state.
    #[inline(always)]
    pub fn set_drive(&mut self, pos: V, neg: V) {
        (self.pos, self.neg) = (pos, neg);
        (self.inv_pos, self.inv_neg) = (V::ONE / pos, V::ONE / neg);
    }

    /// The drives on positive and negative half-waves.
    #[inline(always)]
    pub fn drive(&self) -> (V, V) {
        (self.pos, self.neg)
    }
}

impl<V: FloatVector, S: Node<V>> Node<V> for Asymmetric<V, S> {
    const LATENCY: usize = S::LATENCY;
    const FMA_OPS: usize = S::FMA_OPS + 2;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        let positive = x.cmp_gt(V::ZERO);
        let k = positive.select(self.pos, self.neg);
        let inv = positive.select(self.inv_pos, self.inv_neg);
        self.inner.tick_p::<P>(x * k) * inv
    }

    #[inline(always)]
    fn reset(&mut self) {
        self.inner.reset();
    }
}

/// An odd shaper plus a scaled even one: `$O(x) + a E(x)$`.
///
/// `a` sets the second-harmonic level independently of the odd shaper's compression.
/// With [`AlgebraicEven`] for `E` the even part is `a x^2` at low levels, so its
/// harmonics are present at every level (unlike [`Asymmetric`]). It adds DC as well.
#[derive(Debug, Clone, Copy)]
pub struct OddEven<V, O, E> {
    /// The odd (symmetric) shaper.
    pub odd: O,
    /// The even shaper.
    pub even: E,
    /// Weight `a` of the even part, per lane (either sign).
    pub amount: V,
}

impl<V: FloatVector, O: Node<V>, E: Node<V>> Node<V> for OddEven<V, O, E> {
    const LATENCY: usize = if O::LATENCY > E::LATENCY { O::LATENCY } else { E::LATENCY };
    const FMA_OPS: usize = O::FMA_OPS + E::FMA_OPS + 1;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        let o = self.odd.tick_p::<P>(x);
        self.amount.mul_adde(self.even.tick_p::<P>(x), o)
    }

    #[inline(always)]
    fn reset(&mut self) {
        self.odd.reset();
        self.even.reset();
    }
}

/// Drive in, shaper, drive back out: `$\frac{S(g x)}{g}$`.
///
/// For a shaper with unit slope at 0 the small-signal gain is 1 at every drive, so the
/// drive changes only how hard the signal bends, never its level. That also makes the
/// drive safe to modulate every sample ([`tick_gain_p`](Self::tick_gain_p)): a slow
/// random modulation varies the distortion without an audible tremolo on clean
/// passages.
#[derive(Debug, Clone, Copy)]
pub struct Driven<V, S> {
    /// The shaper.
    pub inner: S,
    gain: V,
    inv_gain: V,
}

#[thermite::no_panic_all]
impl<V: FloatVector, S> Driven<V, S> {
    /// Drives `inner` by `gain` (`> 0`).
    #[inline(always)]
    pub fn new(inner: S, gain: V) -> Self {
        Self {
            inner,
            gain,
            inv_gain: V::ONE / gain,
        }
    }

    /// Changes the drive.
    #[inline(always)]
    pub fn set_gain(&mut self, gain: V) {
        self.gain = gain;
        self.inv_gain = V::ONE / gain;
    }

    /// The drive.
    #[inline(always)]
    pub fn gain(&self) -> V {
        self.gain
    }
}

impl<V: FloatVector, S: Node<V>> Driven<V, S> {
    /// One sample at a drive given for this sample only (the stored drive is unchanged).
    #[inline(always)]
    pub fn tick_gain_p<P: Policy>(&mut self, x: V, gain: V) -> V {
        self.inner.tick_p::<P>(x * gain) / gain
    }
}

impl<V: FloatVector, S: Node<V>> Node<V> for Driven<V, S> {
    const LATENCY: usize = S::LATENCY;
    const FMA_OPS: usize = S::FMA_OPS + 2;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        self.inner.tick_p::<P>(x * self.gain) * self.inv_gain
    }

    #[inline(always)]
    fn reset(&mut self) {
        self.inner.reset();
    }
}

/// A shelf before a shaper and its exact inverse after it.
///
/// The pre-shelf (an [`Svf`] shelf of amplitude `gain`) pushes one side of the spectrum
/// harder into the shaper, and the post-shelf (the same shelf at `1 / gain`) restores the
/// balance. The two shelves are exact inverses (the analog shelf prototype satisfies
/// `$H_{1/G}(s) = 1 / H_G(s)$` and the bilinear transform keeps it), so with a linear
/// shaper the chain is the identity and only the distortion is frequency dependent.
#[derive(Debug, Clone, Copy)]
pub struct Emphasis<V, S> {
    pre: Svf<V>,
    /// The shaper between the shelves.
    pub inner: S,
    post: Svf<V>,
}

#[thermite::no_panic_all]
impl<V: TranscendentalMath, S> Emphasis<V, S> {
    /// High shelf: frequencies above `cutoff` (Hz) are driven `gain` times harder.
    #[inline(always)]
    pub fn high(sample_rate: V, cutoff: V, q: V, gain: V, inner: S) -> Self {
        Self {
            pre: Svf::highshelf_v(sample_rate, cutoff, q, gain),
            inner,
            post: Svf::highshelf_v(sample_rate, cutoff, q, V::ONE / gain),
        }
    }

    /// Low shelf: frequencies below `cutoff` (Hz) are driven `gain` times harder.
    #[inline(always)]
    pub fn low(sample_rate: V, cutoff: V, q: V, gain: V, inner: S) -> Self {
        Self {
            pre: Svf::lowshelf_v(sample_rate, cutoff, q, gain),
            inner,
            post: Svf::lowshelf_v(sample_rate, cutoff, q, V::ONE / gain),
        }
    }

    /// Re-tunes as [`high`](Self::high), keeping the filter states.
    #[inline(always)]
    pub fn set_high(&mut self, sample_rate: V, cutoff: V, q: V, gain: V) {
        self.pre.coefs = Svf::highshelf_v(sample_rate, cutoff, q, gain).coefs;
        self.post.coefs = Svf::highshelf_v(sample_rate, cutoff, q, V::ONE / gain).coefs;
    }

    /// Re-tunes as [`low`](Self::low), keeping the filter states.
    #[inline(always)]
    pub fn set_low(&mut self, sample_rate: V, cutoff: V, q: V, gain: V) {
        self.pre.coefs = Svf::lowshelf_v(sample_rate, cutoff, q, gain).coefs;
        self.post.coefs = Svf::lowshelf_v(sample_rate, cutoff, q, V::ONE / gain).coefs;
    }
}

impl<V: FloatVector + IntoVector<V>, S: Node<V>> Node<V> for Emphasis<V, S> {
    const LATENCY: usize = 2 * <Svf<V> as Node<V>>::LATENCY + S::LATENCY;
    const FMA_OPS: usize = 2 * <Svf<V> as Node<V>>::FMA_OPS + S::FMA_OPS;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        let y = self.inner.tick_p::<P>(self.pre.tick_p::<P>(x));
        self.post.tick_p::<P>(y)
    }

    #[inline(always)]
    fn reset(&mut self) {
        self.pre.reset();
        self.inner.reset();
        self.post.reset();
    }
}

/// Cubic soft clip with hardness `h`: `$u - \frac{4}{27} u^3$` on `u = x h` clamped to
/// -3/2...3/2, so the curve reaches exactly 1 with zero slope at `u = 3/2`. Unit slope
/// at 0 for `h = 1`. Adds only the third harmonic below the knee.
#[derive(Debug, Clone, Copy)]
pub struct CubicClip<V>(pub V);

#[thermite::no_panic_all]
impl<V: FloatVector> Node<V> for CubicClip<V> {
    const LATENCY: usize = 0;
    const FMA_OPS: usize = 3;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        let lim: V = const_splat!(ratio <V::Element>: 3 / 2);
        let u = (x * self.0).max(-lim).min(lim);
        let c: V = const_splat!(ratio <V::Element>: 4 / 27);
        (c * u * u).nmul_adde(u, u)
    }

    #[inline(always)]
    fn reset(&mut self) {}
}

/// Rational tanh with hardness `h`: the [3/2] Pade approximant `$\frac{u (27 + u^2)}{27 +
/// 9 u^2}$` of `tanh(u)`, `u = x h` clamped to -3...3, where it reaches exactly 1 with
/// zero slope. One division, within 0.025 of `tanh` everywhere.
#[derive(Debug, Clone, Copy)]
pub struct PadeTanh<V>(pub V);

#[thermite::no_panic_all]
impl<V: FloatVector> Node<V> for PadeTanh<V> {
    const LATENCY: usize = 0;
    const FMA_OPS: usize = 5;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        let three: V = const_splat!(int <V::Element>: 3);
        let u = (x * self.0).max(-three).min(three);
        let u2 = u * u;
        let c27: V = const_splat!(int <V::Element>: 27);
        let c9: V = const_splat!(int <V::Element>: 9);
        u * (c27 + u2) / u2.mul_adde(c9, c27)
    }

    #[inline(always)]
    fn reset(&mut self) {}
}

/// Rational tanh with hardness `h`: the [7/6] convergent of Lambert's continued
/// fraction,
///
/// ```math
/// \tanh u \approx \frac{u (135135 + 17325 u^2 + 378 u^4 + u^6)}{135135 + 62370 u^2 +
/// 3150 u^4 + 28 u^6},
/// ```
///
/// on `u = x h` clamped to -5...5 and the result to -1...1. Within `1e-6` of `tanh` for
/// `|u| < 3` and `1e-4` beyond, with one division and no exponential.
#[derive(Debug, Clone, Copy)]
pub struct FastTanh<V>(pub V);

#[thermite::no_panic_all]
impl<V: FloatVector> Node<V> for FastTanh<V> {
    const LATENCY: usize = 0;
    const FMA_OPS: usize = 9;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        let five: V = const_splat!(int <V::Element>: 5);
        let u = (x * self.0).max(-five).min(five);
        let u2 = u * u;
        let n = u2
            .mul_adde(u2 + const_splat!(int <V::Element>: 378), const_splat!(int <V::Element>: 17325))
            .mul_adde(u2, const_splat!(int <V::Element>: 135135));
        let d = u2
            .mul_adde(const_splat!(int <V::Element>: 28), const_splat!(int <V::Element>: 3150))
            .mul_adde(u2, const_splat!(int <V::Element>: 62370))
            .mul_adde(u2, const_splat!(int <V::Element>: 135135));
        (u * n / d).max(-V::ONE).min(V::ONE)
    }

    #[inline(always)]
    fn reset(&mut self) {}
}

/// Sine wavefolder with hardness `h`: `$\sin(\frac{\pi}{2} x h)$`. Unit peak at `x h =
/// 1`. Louder inputs fold back down instead of clipping, adding harmonics that move
/// with level.
#[derive(Debug, Clone, Copy)]
pub struct SineFold<V>(pub V);

#[thermite::no_panic_all]
impl<V: TranscendentalMathWithPolicy> Node<V> for SineFold<V> {
    const LATENCY: usize = 0;
    const FMA_OPS: usize = 12;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        (x * self.0 * V::HALF).sin_pi_p::<P>()
    }

    #[inline(always)]
    fn reset(&mut self) {}
}

/// Hardened tanh with hardness `h`: `$\operatorname{sgn}(u) \tanh(|u|^N)^{1/N}$`, `u = x
/// h`. Unit slope at 0 and bounded by 1 like [`Tanh`], with a knee that sharpens as `N`
/// grows (`N = 1` is `tanh`, large `N` approaches a hard clip).
#[derive(Debug, Clone, Copy)]
pub struct HardTanh<V, const N: u32>(pub V);

#[thermite::no_panic_all]
impl<V: TranscendentalMathWithPolicy, const N: u32> Node<V> for HardTanh<V, N> {
    const LATENCY: usize = 0;
    const FMA_OPS: usize = 40;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        let u = x * self.0;
        let a = u.abs();
        let mut p = a;
        let mut i = 1;
        while i < N {
            p *= a;
            i += 1;
        }
        let inv_n = V::ONE / V::splat(<V::Element as thermite::element::FloatElement>::from_int(N as thermite::LargeInt));
        let t = p.tanh_p::<P>();
        // t^(1/N). Where |u|^N underflows, tanh(|u|^N) = |u|^N and the root is |u|.
        let r = t.cmp_gt(V::MIN_POSITIVE).select((t.ln_p::<P>() * inv_n).exp_p::<P>(), a);
        r.copysign(u)
    }

    #[inline(always)]
    fn reset(&mut self) {}
}
