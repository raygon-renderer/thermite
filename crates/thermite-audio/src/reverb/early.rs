//! Early reflections: sparse tap sets for [`SparseFir`](thermite_dsp::conv::SparseFir).
//!
//! - [`scatter_taps`]: random scatterer taps with an exponential envelope, stereo.
//! - [`moorer_taps`]: Moorer's 19 taps from a geometric simulation of Boston Symphony
//!   Hall (Moorer 1979, Table 3).
//! - [`random_directions`] and [`encode_taps`]: each tap from its own direction on a
//!   16-channel (3rd order) ambisonic bus, one sparse FIR per channel, so one shared
//!   reflection network serves many sources.

use num_traits::ToPrimitive;
use thermite::math::TranscendentalMath;
use thermite::prelude::*;
use thermite_special::RealSpecialMath;

use thermite_dsp::conv::Tap;
use thermite_dsp::math::hash1;
use crate::spatial::ambisonics::Encoder;

/// Uniform in [0, 1) from draw `k` of stream `seed`, `salt` picking the value.
#[inline(always)]
#[thermite::no_panic]
fn uniform<E: FloatElement>(seed: u64, k: usize, salt: u64) -> E {
    let h = hash1(
        seed.wrapping_mul(0xD1B5_4A32_D192_ED03)
            .wrapping_add((k as u64).wrapping_mul(8))
            .wrapping_add(salt),
    );
    E::from_ratio((h >> 40) as thermite::LargeInt, 1 << 24)
}

/// Sorts `taps[..n]` (and `other[..n]` alongside) by delay and merges equal delays by
/// summing their gains (coincident taps add). Returns the merged count.
#[inline(always)]
fn merge<E: FloatElement>(taps: &mut [Tap<E>], other: &mut [Tap<E>], n: usize) -> usize {
    for i in 1..n {
        let mut j = i;
        while j > 0 && taps[j - 1].delay > taps[j].delay {
            taps.swap(j - 1, j);
            other.swap(j - 1, j);
            j -= 1;
        }
    }
    let mut out = 0;
    for i in 0..n {
        if out > 0 && taps[out - 1].delay == taps[i].delay {
            taps[out - 1].gain = taps[out - 1].gain + taps[i].gain;
            other[out - 1].gain = other[out - 1].gain + other[i].gain;
        } else {
            taps[out] = taps[i];
            other[out] = other[i];
            out += 1;
        }
    }
    out
}

/// Scales `taps` to unit energy (sum of squared gains 1). Silent lists stay silent.
#[inline(always)]
#[thermite::no_panic]
fn normalize<E: FloatElement>(taps: &mut [Tap<E>]) {
    let mut e = E::ZERO;
    for t in taps.iter() {
        e = e + t.gain * t.gain;
    }
    if e > E::ZERO {
        let s = E::ONE / E::sqrt(e);
        for t in taps.iter_mut() {
            t.gain = t.gain * s;
        }
    }
}

/// Random scatterer reflections into `left` and `right` (`count` slots each, returning the
/// tap count after merging coincident delays): delays uniform in 3...80 ms, gains
/// `exp(-t / 30 ms) U(0.5, 1)` with a random sign, each panned at a random `p` in [0, 1)
/// with equal-power gains `cos(p pi / 2)`, `sin(p pi / 2)`, each channel scaled to unit
/// energy.
#[inline(always)]
pub fn scatter_taps<V: TranscendentalMath>(
    sample_rate: u32,
    count: usize,
    seed: u64,
    left: &mut [Tap<V::Element>],
    right: &mut [Tap<V::Element>],
) -> usize
where
    V::Element: ToPrimitive,
{
    let n = count.min(left.len()).min(right.len());
    let fs = V::Element::from_int(sample_rate as thermite::LargeInt);
    let (t0, t1) = (
        const { <V::Element as FloatElement>::ConstRatio::<3, 1000>::VALUE },
        const { <V::Element as FloatElement>::ConstRatio::<80, 1000>::VALUE },
    );
    let decay = const { <V::Element as FloatElement>::ConstRatio::<30, 1000>::VALUE };
    for k in 0..n {
        let t = t0 + (t1 - t0) * uniform::<V::Element>(seed, k, 0);
        let mag = const { <V::Element as FloatElement>::ConstRatio::<1, 2>::VALUE }
            + const { <V::Element as FloatElement>::ConstRatio::<1, 2>::VALUE } * uniform::<V::Element>(seed, k, 1);
        let sign =
            if uniform::<V::Element>(seed, k, 2) < const { <V::Element as FloatElement>::ConstRatio::<1, 2>::VALUE } {
                -V::Element::ONE
            } else {
                V::Element::ONE
            };
        let p = V::splat(
            uniform::<V::Element>(seed, k, 3) * const { <V::Element as FloatElement>::ConstRatio::<1, 2>::VALUE },
        );
        let env = (V::splat(-(t / decay))).exp().extract::<0>();
        let (s, c) = p.sincos_pi();
        let g = env * mag * sign;
        let delay = V::Element::floor(t * fs + const { <V::Element as FloatElement>::ConstRatio::<1, 2>::VALUE })
            .to_u32()
            .expect("delay fits u32");
        left[k] = Tap {
            delay,
            gain: g * c.extract::<0>(),
        };
        right[k] = Tap {
            delay,
            gain: g * s.extract::<0>(),
        };
    }
    let n = merge(left, right, n);
    normalize(&mut left[..n]);
    normalize(&mut right[..n]);
    n
}

/// Moorer's Table 3 (Boston Symphony Hall): tap times in units of 0.1 ms and gains in
/// thousandths, the direct sound first.
const MOORER_TAPS: [(u32, i64); 19] = [
    (0, 1000),
    (43, 841),
    (215, 504),
    (225, 491),
    (268, 379),
    (270, 380),
    (298, 346),
    (458, 289),
    (485, 272),
    (572, 192),
    (587, 193),
    (595, 217),
    (612, 181),
    (707, 180),
    (708, 181),
    (726, 176),
    (741, 142),
    (753, 167),
    (797, 134),
];

/// Moorer's early-reflection taps (Table 3) at `sample_rate` into `out` (returns the
/// count, 18, or 19 with `direct`): times rounded to samples, the paper's gains.
#[inline(always)]
#[thermite::no_panic]
pub fn moorer_taps<E: FloatElement>(sample_rate: u32, direct: bool, out: &mut [Tap<E>]) -> usize {
    let mut n = 0;
    for &(tenth_ms, milli) in &MOORER_TAPS[if direct { 0 } else { 1 }..] {
        if n == out.len() {
            break;
        }
        let delay = (tenth_ms as u64 * sample_rate as u64 + 5_000) / 10_000;
        out[n] = Tap {
            delay: delay as u32,
            gain: E::from_ratio(milli as thermite::LargeInt, 1000),
        };
        n += 1;
    }
    n
}

/// Fills `out` with directions uniform on the sphere (unit vectors, x front, y left,
/// z up), or, with `max_elevation` below 1, with `z` limited to `-max_elevation ...
/// max_elevation` (scatterers around a listener rather than above).
#[inline(always)]
#[thermite::no_panic]
pub fn random_directions<V: TranscendentalMath>(seed: u64, max_elevation: V::Element, out: &mut [[V::Element; 3]]) {
    for (k, d) in out.iter_mut().enumerate() {
        // Uniform z and azimuth give a uniform direction (Archimedes).
        let z =
            (uniform::<V::Element>(seed, k, 4) + uniform::<V::Element>(seed, k, 4) - V::Element::ONE) * max_elevation;
        let az = V::splat(uniform::<V::Element>(seed, k, 5)) * V::TWO;
        let (s, c) = az.sincos_pi();
        let r = V::Element::sqrt(V::Element::ONE - z * z);
        *d = [r * c.extract::<0>(), r * s.extract::<0>(), z];
    }
}

/// Encodes taps with directions onto an order-`L` ambisonic bus of `N` channels
/// (ACN / SN3D, as [`Encoder`]): channel `c`'s list is `out[c * taps.len() ..][..
/// taps.len()]`, each tap with gain `gain * Y_c(direction)`.
///
/// # Panics
///
/// If `directions` and `taps` differ in length or `out` holds fewer than `N` lists.
#[inline(always)]
pub fn encode_taps<V: RealSpecialMath, const L: usize, const N: usize>(
    taps: &[Tap<V::Element>],
    directions: &[[V::Element; 3]],
    out: &mut [Tap<V::Element>],
) {
    let (n, lanes) = (taps.len(), V::LANES);
    assert_eq!(directions.len(), n, "one direction per tap");
    assert!(out.len() >= N * n, "N lists of taps.len()");
    let enc = Encoder::<V, L, N>::new();
    let mut weights = [V::Element::ZERO; 64 * 16];
    assert!(lanes * N <= weights.len(), "lanes x channels fits the weight scratch");
    let mut k = 0;
    while k < n {
        let rows = lanes.min(n - k);
        let (mut x, mut y, mut z) = (V::ZERO, V::ZERO, V::ONE);
        for j in 0..rows {
            let d = directions[k + j];
            (x, y, z) = (x.insertv(j, d[0]), y.insertv(j, d[1]), z.insertv(j, d[2]));
        }
        enc.encode(x, y, z, &mut weights[..rows * N]);
        for j in 0..rows {
            for c in 0..N {
                let t = taps[k + j];
                out[c * n + k + j] = Tap {
                    delay: t.delay,
                    gain: t.gain * weights[j * N + c],
                };
            }
        }
        k += lanes;
    }
}
