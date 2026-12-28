//! Distributions over raw random bits.
//!
//! Every function maps a vector of random words `V::Bits` (one `u32` per `f32`
//! lane, one `u64` per `f64` lane) to a float vector `V`, so they compose with
//! any generator and any lane shape: feed them `next_u32` of a `u32xN`
//! generator for `f32xN`, `next_u64` of a `u64xN` one for `f64xN`.
//!
//! The uniforms take the top mantissa-width bits (23 for `f32`, 52 for `f64`),
//! a grid of `2^-23` / `2^-52`. Through `-ln u` that bounds the exponential at
//! about 15.9 / 36.0 and the Box-Muller normal at about 5.6 / 8.5 sigma.
//!
//! Each transcendental distribution has a `_p` form taking a math [`Policy`].

use thermite::{
    element::float::FloatElementWithBits,
    math::{
        TranscendentalMathWithPolicy,
        policy::{DefaultPolicy, Policy},
    },
    prelude::*,
};

/// Floats the distributions are defined for.
pub trait RandomFloat: FloatElementWithBits {
    /// Quarter-word width `q` of [`normal_fast`]'s Irwin-Hall sum.
    #[doc(hidden)]
    const IH4_Q: u32;
    /// [`normal_fast`] scale and offset, from `scripts/distr_consts.py`.
    #[doc(hidden)]
    const IH4_SCALE: Self;
    #[doc(hidden)]
    const IH4_OFFSET: Self;
}

impl RandomFloat for f32 {
    const IH4_Q: u32 = 8;
    const IH4_SCALE: f32 = 6.928256088876265075168553;
    const IH4_OFFSET: f32 = 10.37885238314081115752789;
}

impl RandomFloat for f64 {
    const IH4_Q: u32 = 16;
    const IH4_SCALE: f64 = 6.92820323108205818298556;
    const IH4_OFFSET: f64 = 10.39225198862724466844362;
}

/// The float vectors the distributions are defined for.
pub trait RandomVector: FloatVectorWithBits<Element: RandomFloat> {}

impl<V: FloatVectorWithBits<Element: RandomFloat>> RandomVector for V {}

/// Bits per element.
#[inline(always)]
const fn width<V: RandomVector>() -> u32 {
    8 * core::mem::size_of::<V::Element>() as u32
}

/// The top mantissa-width bits of `bits` placed under exponent `e_bits`:
/// a float uniform on `[e, 2e)` for the power of two `e`.
#[inline(always)]
#[thermite::no_panic]
fn mantissa_fill<V: RandomVector>(bits: V::Bits, e: V) -> V {
    let m = <V::Element as FloatElementWithBits>::MANTISSA_BITS;
    V::from_bits((bits >> (width::<V>() - m)) | e.into_bits())
}

/// Uniform on `[0, 1)`.
#[inline(always)]
#[thermite::no_panic]
pub fn uniform<V: RandomVector>(bits: V::Bits) -> V {
    mantissa_fill(bits, V::ONE) - V::ONE
}

/// Uniform on `(0, 1]`: never zero, so `ln` of it is finite.
#[inline(always)]
#[thermite::no_panic]
pub fn uniform_open0<V: RandomVector>(bits: V::Bits) -> V {
    // 2 - [1, 2) is exact (Sterbenz) and lands in (0, 1].
    V::TWO - mantissa_fill(bits, V::ONE)
}

/// Uniform on `[-1, 1)`.
#[inline(always)]
#[thermite::no_panic]
pub fn uniform_pm1<V: RandomVector>(bits: V::Bits) -> V {
    mantissa_fill(bits, V::TWO) - thermite::const_splat!(int <V::Element>: 3)
}

/// `true` with probability `p` (`p` on `[0, 1]`).
#[inline(always)]
#[thermite::no_panic]
pub fn bernoulli<V: RandomVector>(bits: V::Bits, p: V) -> V::Mask {
    uniform::<V>(bits).cmp_lt(p)
}

/// Standard exponential, `-ln u` for `u` on `(0, 1]`.
#[inline(always)]
#[thermite::no_panic]
pub fn exponential_p<V: RandomVector + TranscendentalMathWithPolicy, P: Policy>(bits: V::Bits) -> V {
    -uniform_open0::<V>(bits).ln_p::<P>()
}

/// [`exponential_p`] with the default policy.
#[inline(always)]
#[thermite::no_panic]
pub fn exponential<V: RandomVector + TranscendentalMathWithPolicy>(bits: V::Bits) -> V {
    exponential_p::<V, DefaultPolicy>(bits)
}

/// Two independent standard normals from two words per lane (Box-Muller):
/// `r = sqrt(-2 ln u1)`, `(r cos(pi v), r sin(pi v))` with `u1` on `(0, 1]` and
/// `v` on `[-1, 1)`.
#[inline(always)]
#[thermite::no_panic]
pub fn normal_pair_p<V: RandomVector + TranscendentalMathWithPolicy, P: Policy>(b1: V::Bits, b2: V::Bits) -> (V, V) {
    let r = (exponential_p::<V, P>(b1) * V::TWO).sqrt();
    let (s, c) = uniform_pm1::<V>(b2).sincos_pi_p::<P>();
    (r * c, r * s)
}

/// [`normal_pair_p`] with the default policy.
#[inline(always)]
#[thermite::no_panic]
pub fn normal_pair<V: RandomVector + TranscendentalMathWithPolicy>(b1: V::Bits, b2: V::Bits) -> (V, V) {
    normal_pair_p::<V, DefaultPolicy>(b1, b2)
}

/// One standard normal (the cosine half of [`normal_pair_p`]).
#[inline(always)]
#[thermite::no_panic]
pub fn normal_p<V: RandomVector + TranscendentalMathWithPolicy, P: Policy>(b1: V::Bits, b2: V::Bits) -> V {
    let r = (exponential_p::<V, P>(b1) * V::TWO).sqrt();
    r * uniform_pm1::<V>(b2).cos_pi_p::<P>()
}

/// [`normal_p`] with the default policy.
#[inline(always)]
#[thermite::no_panic]
pub fn normal<V: RandomVector + TranscendentalMathWithPolicy>(b1: V::Bits, b2: V::Bits) -> V {
    normal_p::<V, DefaultPolicy>(b1, b2)
}

/// Approximate standard normal from ONE word per lane, integer ops and one
/// FMA: the Irwin-Hall sum of the word's four quarter-words (8-bit for `f32`,
/// 16-bit for `f64`), scaled to mean 0 and variance 1.
///
/// Not Gaussian in the tails: bounded at about `±2 sqrt(3) ≈ ±3.46`, excess
/// kurtosis -0.3, and on a grid of `4 * (2^q - 1) + 1` levels (1021 for
/// `f32`). Meant for noise that is filtered afterwards, where the shape may not
/// be audible.
#[inline(always)]
#[thermite::no_panic]
pub fn normal_fast<V: RandomVector>(bits: V::Bits) -> V {
    let q = <V::Element as RandomFloat>::IH4_Q;
    let m = <V::Element as FloatElementWithBits>::MANTISSA_BITS;
    let lo = !V::Bits::ZERO >> (width::<V>() - q);

    let s = (bits & lo) + ((bits >> q) & lo) + ((bits >> (2 * q)) & lo) + (bits >> (3 * q));

    // x = 1 + s / 2^(q+2), exact, and normal = x * SCALE - OFFSET.
    let x = V::from_bits((s << (m - q - 2)) | V::ONE.into_bits());
    x.mul_adde(
        V::splat(<V::Element as RandomFloat>::IH4_SCALE),
        -V::splat(<V::Element as RandomFloat>::IH4_OFFSET),
    )
}

/// Lognormal: `exp(mu + sigma * n)` for a standard normal `n`.
#[inline(always)]
#[thermite::no_panic]
pub fn lognormal_p<V: RandomVector + TranscendentalMathWithPolicy, P: Policy>(
    b1: V::Bits,
    b2: V::Bits,
    mu: V,
    sigma: V,
) -> V {
    normal_p::<V, P>(b1, b2).mul_adde(sigma, mu).exp_p::<P>()
}

/// [`lognormal_p`] with the default policy.
#[inline(always)]
#[thermite::no_panic]
pub fn lognormal<V: RandomVector + TranscendentalMathWithPolicy>(b1: V::Bits, b2: V::Bits, mu: V, sigma: V) -> V {
    lognormal_p::<V, DefaultPolicy>(b1, b2, mu, sigma)
}

/// Pareto with minimum `scale` and shape `alpha`: `scale * u^(-1/alpha)` for
/// `u` on `(0, 1]`, evaluated as `scale * exp(E / alpha)` with `E`
/// [`exponential_p`].
#[inline(always)]
#[thermite::no_panic]
pub fn pareto_p<V: RandomVector + TranscendentalMathWithPolicy, P: Policy>(bits: V::Bits, scale: V, alpha: V) -> V {
    scale * (exponential_p::<V, P>(bits) / alpha).exp_p::<P>()
}

/// [`pareto_p`] with the default policy.
#[inline(always)]
#[thermite::no_panic]
pub fn pareto<V: RandomVector + TranscendentalMathWithPolicy>(bits: V::Bits, scale: V, alpha: V) -> V {
    pareto_p::<V, DefaultPolicy>(bits, scale, alpha)
}
