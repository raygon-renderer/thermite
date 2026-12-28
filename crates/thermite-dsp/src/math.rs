//! Helper functions, per lane.
//!
//! Interpolation, clamping, smoothing curves, `sinc` and squares are Thermite's own
//! (`t.mix(a, b)`, `clamp`, `smoothstep`, `sinc_pi`). Helpers that evaluate a
//! transcendental function come in pairs, `name_p::<P>` and `name` (the default policy),
//! like Thermite's math traits. The scalar hashes at the bottom are for seeding, not
//! per-sample use.

use num_traits::{NumCast, ToPrimitive};
use thermite::const_splat;
use thermite::element::FloatElement;
use thermite::math::TranscendentalMathWithPolicy;
use thermite::math::policy::{DefaultPolicy, Policy};
use thermite::math::specialized::FlushDenormals;
use thermite::prelude::*;

/// Removes denormals from feedback state as `P`'s
/// [`DenormalBehavior`](thermite::math::policy::DenormalBehavior) says (see
/// [`crate::policy`], "Denormals"). Composite lanes (`Dual`, `Compensated`) pass through
/// unchanged.
#[inline(always)]
#[thermite::no_panic]
pub fn flush<V: FloatVector, P: Policy>(x: V) -> V {
    match FlushDenormals::<P>::flush_denormals([x]) {
        Some([y]) => y,
        None => x,
    }
}

/// [`flush`] on several values at once.
#[inline(always)]
#[thermite::no_panic]
pub fn flush_n<V: FloatVector, P: Policy, const N: usize>(x: [V; N]) -> [V; N] {
    FlushDenormals::<P>::flush_denormals(x).unwrap_or(x)
}

/// `x` as an integer lane element.
///
/// # Panics
///
/// If `x` does not fit `E`.
#[doc(hidden)]
#[inline(always)]
pub fn int<E: NumCast>(x: u32) -> E {
    E::from(x).expect("fits every lane width")
}

/// `n` in every lane, as a float.
#[inline(always)]
#[thermite::no_panic]
pub fn count<V: FloatVector>(n: usize) -> V {
    V::splat(<V::Element as FloatElement>::from_int(n as thermite::LargeInt))
}

/// `seconds` at `sample_rate` Hz as a whole number of samples, rounded to nearest
/// (halves up): `round(t * sample_rate)` for delay lengths.
///
/// # Panics
///
/// If the product is negative, NaN, or too large for `usize`.
#[inline(always)]
pub fn seconds_to_samples<E: FloatElement + ToPrimitive>(seconds: E, sample_rate: E) -> usize {
    (seconds * sample_rate + const { E::ConstRatio::<1, 2>::VALUE })
        .to_usize()
        .expect("seconds * sample_rate is a sample count")
}

/// `seconds` at `sample_rate` Hz rounded up to whole samples, for buffer sizes that
/// must reach back at least that far.
///
/// # Panics
///
/// As [`seconds_to_samples`].
#[inline(always)]
pub fn seconds_to_samples_ceil<E: FloatElement + ToPrimitive>(seconds: E, sample_rate: E) -> usize {
    let t = seconds * sample_rate;
    let n = t.to_usize().expect("seconds * sample_rate is a sample count");
    if E::from_int(n as thermite::LargeInt) < t {
        n + 1
    } else {
        n
    }
}

/// Linear de-interpolation: recovers `t` from `x = t.mix(a, b)`.
#[inline(always)]
#[thermite::no_panic]
pub fn delerp<V: FloatVector>(a: V, b: V, x: V) -> V {
    (x - a) / (b - a)
}

/// Decibels to amplitude: `10^(db / 20)`.
#[inline(always)]
#[thermite::no_panic]
pub fn db_amp_p<V: TranscendentalMathWithPolicy, P: Policy>(db: V) -> V {
    (db * const_splat!(ratio <V::Element>: 1 / 20)).exp10_p::<P>()
}

/// [`db_amp_p`] under the default policy.
#[inline(always)]
#[thermite::no_panic]
pub fn db_amp<V: TranscendentalMathWithPolicy>(db: V) -> V {
    db_amp_p::<V, DefaultPolicy>(db)
}

/// Amplitude (`gain > 0`) to decibels: `20 log10(gain)`.
#[inline(always)]
#[thermite::no_panic]
pub fn amp_db_p<V: TranscendentalMathWithPolicy, P: Policy>(gain: V) -> V {
    gain.log10_p::<P>() * const_splat!(int <V::Element>: 20)
}

/// [`amp_db_p`] under the default policy.
#[inline(always)]
#[thermite::no_panic]
pub fn amp_db<V: TranscendentalMathWithPolicy>(gain: V) -> V {
    amp_db_p::<V, DefaultPolicy>(gain)
}

/// Catmull-Rom spline through `y1` (at `x = 0`) and `y2` (at `x = 1`), with `y0` and
/// `y3` setting the end slopes. Overshoots by at most 1/8 of the range.
#[inline(always)]
#[thermite::no_panic]
pub fn spline<V: FloatVector>(y0: V, y1: V, y2: V, y3: V, x: V) -> V {
    let (three, four, five): (V, V, V) = (
        const_splat!(int <V::Element>: 3),
        const_splat!(int <V::Element>: 4),
        const_splat!(int <V::Element>: 5),
    );
    let c3 = (y1 - y2).mul_adde(three, y3 - y0);
    // 2 y0 + 4 y2 - 5 y1 - y3.
    let c2 = y0.mul_adde(V::TWO, y2.mul_adde(four, y1.nmul_adde(five, -y3)));
    let inner = x.mul_adde(c3, c2);
    let mid = x.mul_adde(inner, y2 - y0);
    (x * V::HALF).mul_adde(mid, y1)
}

/// Sine at `hz` Hz of time `t` seconds: `sin(2 pi hz t)`, with the argument reduced
/// exactly as `sin_pi(2 hz t)`.
#[inline(always)]
#[thermite::no_panic]
pub fn sin_hz_p<V: TranscendentalMathWithPolicy, P: Policy>(hz: V, t: V) -> V {
    ((hz + hz) * t).sin_pi_p::<P>()
}

/// [`sin_hz_p`] under the default policy.
#[inline(always)]
#[thermite::no_panic]
pub fn sin_hz<V: TranscendentalMathWithPolicy>(hz: V, t: V) -> V {
    sin_hz_p::<V, DefaultPolicy>(hz, t)
}

/// Cosine at `hz` Hz of time `t` seconds: `cos(2 pi hz t)`.
#[inline(always)]
#[thermite::no_panic]
pub fn cos_hz_p<V: TranscendentalMathWithPolicy, P: Policy>(hz: V, t: V) -> V {
    ((hz + hz) * t).cos_pi_p::<P>()
}

/// [`cos_hz_p`] under the default policy.
#[inline(always)]
#[thermite::no_panic]
pub fn cos_hz<V: TranscendentalMathWithPolicy>(hz: V, t: V) -> V {
    cos_hz_p::<V, DefaultPolicy>(hz, t)
}

/// Cubic bend of `x` in -1...1 by `b`: `(1 + b) x - b x^3`. Keeps -1, 0 and 1 fixed.
/// `b > 0` pushes values outward (toward a square), `b < 0` inward (toward the
/// center). Monotonic on -1...1 for `-1 <= b <= 1/2` (the slope is `1 + b` at 0 and `1
/// - 2b` at the ends).
#[inline(always)]
#[thermite::no_panic]
pub fn bend<V: FloatVector>(x: V, b: V) -> V {
    // (1 + b) x - b x^3 = x + b x (1 - x^2).
    let t = x * x.nmul_adde(x, V::ONE);
    b.mul_adde(t, x)
}

/// Wraps `x` into 0...1, `x - floor(x)`.
#[inline(always)]
#[thermite::no_panic]
pub fn wrap<V: FloatVector>(x: V) -> V {
    x - x.floor()
}

/// Folds `x` into 0...1 as a triangle wave (mirroring at the ends).
#[inline(always)]
#[thermite::no_panic]
pub fn mirror<V: FloatVector>(x: V) -> V {
    let x = x.mul_adde(V::HALF, -V::HALF);
    ((x - x.floor()) - V::HALF).abs() * V::TWO
}

/// SplitMix hash as an indexed random number generator: pseudorandom `f64` in 0...1
/// Scalar, for seeding.
#[inline(always)]
pub const fn rnd1(x: u64) -> f64 {
    let x = x ^ 0x5555_5555_5555_5555;
    let x = x.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    let x = x ^ (x >> 31);
    (x >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
}

/// 64-bit hash (with degski's finalizer). Scalar, for seeding.
#[inline(always)]
pub const fn hash1(x: u64) -> u64 {
    let x = x ^ 0x5555_5555_5555_5555;
    let x = x.wrapping_mul(0x517c_c1b7_2722_0a95);
    let x = (x ^ (x >> 32)).wrapping_mul(0xd6e8_feb8_6659_fd93);
    let x = (x ^ (x >> 32)).wrapping_mul(0xd6e8_feb8_6659_fd93);
    x ^ (x >> 32)
}
