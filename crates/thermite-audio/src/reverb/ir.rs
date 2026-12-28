//! Synthetic impulse responses for convolution reverb ([`thermite_dsp::conv`]).
//!
//! Renders are time-major frames `[T][channels]`, the bus layout, which
//! [`Upols::set_ir_frames`](thermite_dsp::conv::Upols::set_ir_frames) loads directly. Lanes
//! are channels, and channel `c`'s noise depends only on `seed + c`, so a render does
//! not depend on the vector width it ran at.

use num_traits::{NumCast, ToPrimitive};
use thermite::const_splat;
use thermite::math::policy::{DefaultPolicy, Policy};
use thermite::math::{TranscendentalMath, TranscendentalMathWithPolicy};
use thermite::prelude::*;

use thermite_dsp::filter::{Biquad, BiquadCoefs, Svf};
use thermite_dsp::node::Node;
use thermite_dsp::noise::GaussNoise;
use thermite_dsp::random::DefaultRng;
use thermite_rng::distr::RandomFloat;

/// How [`NoiseIr`] splits the spectrum into its three bands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Crossover {
    /// Separate band designs (as scipy's `butter`): 4th-order Butterworth lowpass at the
    /// low crossover, 4th-order Butterworth bandpass between the two
    /// ([`BiquadCoefs::butter_bandpass`]), 4th-order Butterworth highpass at the high
    /// crossover. Their powers sum to roughly, not exactly, 1.
    Butterworth,
    /// A power-complementary tree of 4th-order Butterworth filters: low `LP(f1)`, mid
    /// `HP(f1) LP(f2)`, high `HP(f1) HP(f2)`. A Butterworth lowpass and highpass at the
    /// same cutoff satisfy `|LP|^2 + |HP|^2 = 1`, so with independent noise per band the
    /// band powers sum to exactly 1 at every frequency.
    Complementary,
}

/// Exponentially decaying noise in three bands, each with its own decay time.
///
/// Per channel and band: standard normal noise, band filtered, times `exp(-ln(1000) t /
/// rt)` (60 dB down at `rt`), then the bands summed, faded in by `1 - exp(-(t - predelay) /
/// onset)` after the predelay (silent before it), and scaled to unit energy. Each
/// channel and band has its own noise, so channels are decorrelated.
#[derive(Debug, Clone, Copy)]
pub struct NoiseIr<E> {
    /// Sample rate of the response in Hz.
    pub sample_rate: u32,
    /// Low, mid and high bands' 60 dB decay times in seconds.
    pub rt: [E; 3],
    /// Low / mid and mid / high crossover frequencies in Hz, held to at most 0.49 of the
    /// sample rate.
    pub xover: [E; 2],
    /// How the noise is split into bands.
    pub crossover: Crossover,
    /// Silence before the response, in seconds.
    pub predelay: E,
    /// Fade-in time constant after the predelay, in seconds (0 for a step).
    pub onset: E,
    /// Seed of the noise. Channel `c` depends only on `seed + c`.
    pub seed: u64,
}

#[thermite::no_panic_all]
impl<E: FloatElement + ToPrimitive> NoiseIr<E> {
    /// A short, dry default: decay times 0.1 / 0.3 / 0.35 s, crossovers 500 Hz and 4
    /// kHz, predelay 10 ms, onset 20 ms, [`Crossover::Butterworth`], seed 0.
    #[inline(always)]
    pub fn three_band(sample_rate: u32) -> Self {
        let r = |n, d| E::from_ratio(n, d);
        Self {
            sample_rate,
            rt: [r(1, 10), r(3, 10), r(35, 100)],
            xover: [r(500, 1), r(4000, 1)],
            crossover: Crossover::Butterworth,
            predelay: r(1, 100),
            onset: r(2, 100),
            seed: 0,
        }
    }

    /// Samples until the slowest band is `floor_db` dB down, rounded up:
    /// `(predelay + floor_db / 60 * max(rt)) * sample_rate`. At 90 dB the
    /// [`three_band`](Self::three_band) response ends at 0.535 s.
    #[inline(always)]
    #[may_panic]
    pub fn len_to(&self, floor_db: E) -> usize {
        let mut max_rt = self.rt[0];
        for rt in self.rt {
            if rt > max_rt {
                max_rt = rt;
            }
        }
        let seconds = self.predelay + floor_db / const { E::ConstInt::<60>::VALUE } * max_rt;
        let fs = E::from_int(self.sample_rate as thermite::LargeInt);
        <E as FloatElement>::ceil(seconds * fs)
            .to_usize()
            .expect("finite, nonnegative length")
    }
}

/// Lane-group row `t`: channels `g..g + lanes` of frame `t`, zero beyond `lanes`.
#[inline(always)]
fn load_row<V: GenericVector>(out: &[V::Element], t: usize, channels: usize, g: usize, lanes: usize) -> V {
    let row = &out[t * channels + g..][..lanes];
    if lanes == V::LANES {
        return V::from_slice(row);
    }
    let mut v = V::splat(V::Element::ZERO);
    for i in 0..lanes {
        v = v.insertv(i, row[i]);
    }
    v
}

/// Stores the first `lanes` lanes of `v` to channels `g..g + lanes` of frame `t`.
#[inline(always)]
fn store_row<V: GenericVector>(out: &mut [V::Element], t: usize, channels: usize, g: usize, lanes: usize, v: V) {
    let row = &mut out[t * channels + g..][..lanes];
    if lanes == V::LANES {
        v.copy_to_slice(row);
        return;
    }
    for i in 0..lanes {
        row[i] = v.extractv(i);
    }
}

/// Where a band renders: the output frames and the lane group.
struct Group<'a, E> {
    out: &'a mut [E],
    channels: usize,
    g: usize,
    lanes: usize,
}

/// Adds (or, for the first band, writes) `source * exp(rate * t)` to the group.
#[inline(always)]
fn band<V, N, P>(dst: &mut Group<'_, V::Element>, mut source: N, rate: V, first: bool)
where
    V: TranscendentalMathWithPolicy,
    N: Node<V>,
    P: Policy,
{
    let frames = dst.out.len() / dst.channels;
    let mut tv = V::ZERO;
    for t in 0..frames {
        let x = source.tick_p::<P>(V::ZERO) * (rate * tv).exp_p::<P>();
        let y = if first {
            x
        } else {
            x + load_row::<V>(dst.out, t, dst.channels, dst.g, dst.lanes)
        };
        store_row(dst.out, t, dst.channels, dst.g, dst.lanes, y);
        tv += V::ONE;
    }
}

/// 4th-order Butterworth lowpass (`high = false`) or highpass as two SVF sections with
/// `Q_k = 1 / (2 cos((2k - 1) pi / 8))`.
#[inline(always)]
#[thermite::no_panic]
fn butter4<V: TranscendentalMath>(fs: V, cutoff: V, high: bool) -> (Svf<V>, Svf<V>) {
    let eighth: V = const_splat!(ratio <V::Element>: 1 / 8);
    let three_eighths: V = const_splat!(ratio <V::Element>: 3 / 8);
    let q1 = V::ONE / (V::TWO * eighth.cos_pi());
    let q2 = V::ONE / (V::TWO * three_eighths.cos_pi());
    if high {
        (Svf::highpass_v(fs, cutoff, q1), Svf::highpass_v(fs, cutoff, q2))
    } else {
        (Svf::lowpass_v(fs, cutoff, q1), Svf::lowpass_v(fs, cutoff, q2))
    }
}

/// Renders `ir` as `out.len() / channels` frames of `channels` channels into `out`
/// (`[T][channels]`), math functions under policy `P`.
///
/// # Panics
///
/// If `channels` is zero or `out` is not whole frames.
#[thermite::dispatch(V)]
pub fn render_p<V, P>(ir: &NoiseIr<V::Element>, out: &mut [V::Element], channels: usize)
where
    V: FloatVectorWithBits + TranscendentalMathWithPolicy,
    V::Element: DefaultRng + RandomFloat,
    <V::Bits as GenericVector>::Element: NumCast,
    P: Policy,
{
    assert!(channels > 0, "channels must be nonzero");
    let frames = out.len() / channels;
    assert_eq!(out.len(), frames * channels, "out is not whole frames");

    let fs = V::splat(<V::Element as FloatElement>::from_int(
        ir.sample_rate as thermite::LargeInt,
    ));
    // The filters are unstable at and past Nyquist.
    let top = fs * const_splat!(ratio <V::Element>: 49 / 100);
    let (f1, f2) = (V::splat(ir.xover[0]).min(top), V::splat(ir.xover[1]).min(top));
    // exp(rate t) is 60 dB down at t = rt seconds. The limit silences a band with rt = 0
    // after its first sample and keeps `rate t` finite.
    let ln_1000 = V::LN_10 * const_splat!(int <V::Element>: 3);
    let limit: V = const_splat!(int <V::Element>: -1000);
    let mut rate = [V::ZERO; 3];
    let mut seeds = [0u64; 3];
    for b in 0..3 {
        rate[b] = (-ln_1000 / (V::splat(ir.rt[b]) * fs)).max(limit);
        seeds[b] = ir.seed.wrapping_add((b as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    }

    let mut g = 0;
    while g < channels {
        let lanes = (channels - g).min(V::LANES);
        let dst = &mut Group {
            out: &mut *out,
            channels,
            g,
            lanes,
        };
        let noise0 = GaussNoise::<V>::seeded(seeds[0].wrapping_add(g as u64));
        let noise1 = GaussNoise::<V>::seeded(seeds[1].wrapping_add(g as u64));
        let noise2 = GaussNoise::<V>::seeded(seeds[2].wrapping_add(g as u64));
        band::<V, _, P>(dst, (noise0, butter4(fs, f1, false)), rate[0], true);
        match ir.crossover {
            Crossover::Butterworth => {
                let [s1, s2] = BiquadCoefs::<V>::butter_bandpass_v(fs, f1, f2);
                band::<V, _, P>(dst, (noise1, Biquad::new(s1), Biquad::new(s2)), rate[1], false);
                band::<V, _, P>(dst, (noise2, butter4(fs, f2, true)), rate[2], false);
            }
            Crossover::Complementary => {
                band::<V, _, P>(
                    dst,
                    (noise1, butter4(fs, f1, true), butter4(fs, f2, false)),
                    rate[1],
                    false,
                );
                band::<V, _, P>(
                    dst,
                    (noise2, butter4(fs, f1, true), butter4(fs, f2, true)),
                    rate[2],
                    false,
                );
            }
        }
        finish::<V, P>(ir, dst, fs);
        g += V::LANES;
    }
}

/// [`render_p`] under [`DefaultPolicy`].
#[inline(always)]
pub fn render<V>(ir: &NoiseIr<V::Element>, out: &mut [V::Element], channels: usize)
where
    V: FloatVectorWithBits + TranscendentalMathWithPolicy,
    V::Element: DefaultRng + RandomFloat,
    <V::Bits as GenericVector>::Element: NumCast,
{
    render_p::<V, DefaultPolicy>(ir, out, channels);
}

/// Applies the onset fade and scales each channel to unit energy.
#[inline(always)]
fn finish<V: TranscendentalMathWithPolicy, P: Policy>(
    ir: &NoiseIr<V::Element>,
    dst: &mut Group<'_, V::Element>,
    fs: V,
) {
    let frames = dst.out.len() / dst.channels;
    let pre = V::splat(ir.predelay) * fs;
    // Finite for an onset of 0, so 0 * inv_onset is 0: a step just after the predelay.
    let steepest: V = const_splat!(int <V::Element>: 1_000_000);
    let inv_onset = (V::ONE / (V::splat(ir.onset) * fs)).min(steepest);
    let mut energy = V::ZERO;
    let mut tv = V::ZERO;
    for t in 0..frames {
        let td = (tv - pre).max(V::ZERO);
        let x = load_row::<V>(dst.out, t, dst.channels, dst.g, dst.lanes) * (V::ONE - (-td * inv_onset).exp_p::<P>());
        store_row(dst.out, t, dst.channels, dst.g, dst.lanes, x);
        energy = x.mul_adde(x, energy);
        tv += V::ONE;
    }
    // A channel that is silent throughout stays zero.
    let scale = V::ONE / energy.max(V::MIN_POSITIVE).sqrt();
    for t in 0..frames {
        let x = load_row::<V>(dst.out, t, dst.channels, dst.g, dst.lanes) * scale;
        store_row(dst.out, t, dst.channels, dst.g, dst.lanes, x);
    }
}

/// Ambisonic degree of ACN channel `acn`: `floor(sqrt(acn))`.
#[inline(always)]
const fn degree(acn: usize) -> usize {
    let mut l = 0;
    while (l + 1) * (l + 1) <= acn {
        l += 1;
    }
    l
}

/// SN3D gain of ACN channel `acn` in an isotropic diffuse field: `1 / sqrt(2l + 1)`.
///
/// A diffuse field's spherical-harmonic components are uncorrelated with equal power
/// in N3D (orthonormal) normalization, and SN3D is N3D scaled by `1 / sqrt(2l + 1)`.
/// So a diffuse ambisonic tail is one independent unit-energy noise IR per channel,
/// times this gain.
#[inline(always)]
#[thermite::no_panic]
pub fn sn3d_diffuse_gain<V: FloatVector>(acn: usize) -> V {
    let n = V::splat(<V::Element as FloatElement>::from_int(
        (2 * degree(acn) + 1) as thermite::LargeInt,
    ));
    V::ONE / n.sqrt()
}

/// Scales frames `[T][channels]` (ACN order) by [`sn3d_diffuse_gain`] per channel.
///
/// # Panics
///
/// If `channels` is zero or `frames` is not whole frames.
#[thermite::dispatch(V)]
pub fn apply_sn3d_diffuse<V: FloatVector>(frames: &mut [V::Element], channels: usize) {
    assert!(channels > 0, "channels must be nonzero");
    let t_n = frames.len() / channels;
    assert_eq!(frames.len(), t_n * channels, "frames are not whole");
    let mut g = 0;
    while g < channels {
        let lanes = (channels - g).min(V::LANES);
        let mut gain = V::ONE;
        for i in 0..lanes {
            gain = gain.insertv(i, sn3d_diffuse_gain::<V>(g + i).extractv(0));
        }
        for t in 0..t_n {
            let x = load_row::<V>(frames, t, channels, g, lanes) * gain;
            store_row(frames, t, channels, g, lanes, x);
        }
        g += V::LANES;
    }
}
