//! A band-decaying noise IR ([`NoiseIr`]), as velvet noise.
//!
//! That IR is `sum_b F_b (noise_b env_b)`: band filters on decaying noise.
//! Convolution is linear, so the band filters can move to the input: `y = sum_b v_b *
//! (F_b x)`, with `v_b` a velvet sequence carrying band `b`'s envelope. The input is
//! split once ([`BandSplit`], the three bands in three lanes), and each output is three
//! sparse sums ([`SparseFir`] with three inputs).

use num_traits::ToPrimitive;
use thermite::const_splat;
use thermite::math::TranscendentalMath;
use thermite::math::policy::Policy;
use thermite::prelude::*;

use super::{decay, onset, velvet};
use thermite_dsp::conv::{SparseFir, Tap};
use thermite_dsp::filter::{Biquad, BiquadCoefs};
use thermite_dsp::node::{BlockSliceNode, Node};
use crate::reverb::ir::{Crossover, NoiseIr};

/// Stage `lo`, `mid` and `hi` in lanes 0, 1 and 2 (lane 0 of each). Other lanes pass.
#[inline(always)]
fn lanes3<V: FloatVector>(lo: BiquadCoefs<V>, mid: BiquadCoefs<V>, hi: BiquadCoefs<V>) -> BiquadCoefs<V> {
    let mut c = BiquadCoefs::arbitrary(V::ZERO, V::ZERO, V::ONE, V::ZERO, V::ZERO);
    for (j, s) in [lo, mid, hi].iter().enumerate() {
        c.a1 = c.a1.insertv(j, s.a1.extract::<0>());
        c.a2 = c.a2.insertv(j, s.a2.extract::<0>());
        c.b0 = c.b0.insertv(j, s.b0.extract::<0>());
        c.b1 = c.b1.insertv(j, s.b1.extract::<0>());
        c.b2 = c.b2.insertv(j, s.b2.extract::<0>());
    }
    c
}

/// The noise IR's three band filters on one mono signal, low / mid / high in lanes 0,
/// 1, 2: four biquad stages with per-lane coefficients (unused stages pass).
///
/// [`Crossover::Butterworth`]: 4th-order Butterworth lowpass, bandpass and highpass, as
/// [`NoiseIr`]. [`Crossover::Complementary`]: the power-complementary tree.
#[derive(Debug, Clone, Copy)]
pub struct BandSplit<V> {
    stages: [Biquad<V>; 4],
}

impl<V: TranscendentalMath> BandSplit<V> {
    /// Bands split at `xover` Hz (low / mid, mid / high, held to at most `0.49
    /// sample_rate`) at `sample_rate` Hz, by `crossover`.
    ///
    /// # Panics
    ///
    /// If `V` has fewer than three lanes.
    #[inline(always)]
    pub fn new(sample_rate: u32, xover: [V::Element; 2], crossover: Crossover) -> Self {
        assert!(V::LANES >= 3, "the band split needs three lanes");
        let fs = V::splat(V::Element::from_int(sample_rate as thermite::LargeInt));
        // The filters are unstable at and past Nyquist.
        let top = fs * const_splat!(ratio <V::Element>: 49 / 100);
        let (f1, f2) = (V::splat(xover[0]).min(top), V::splat(xover[1]).min(top));
        let eighth: V = const_splat!(ratio <V::Element>: 1 / 8);
        let three_eighths: V = const_splat!(ratio <V::Element>: 3 / 8);
        let (q1, q2) = (
            V::ONE / (V::TWO * eighth.cos_pi()),
            V::ONE / (V::TWO * three_eighths.cos_pi()),
        );
        let pass = BiquadCoefs::arbitrary(V::ZERO, V::ZERO, V::ONE, V::ZERO, V::ZERO);
        let (lp1a, lp1b) = (BiquadCoefs::lowpass_v(fs, f1, q1), BiquadCoefs::lowpass_v(fs, f1, q2));
        let (hp2a, hp2b) = (BiquadCoefs::highpass_v(fs, f2, q1), BiquadCoefs::highpass_v(fs, f2, q2));
        let coefs = match crossover {
            Crossover::Butterworth => {
                let [b1, b2] = BiquadCoefs::butter_bandpass_v(fs, f1, f2);
                [
                    lanes3(lp1a, b1, hp2a),
                    lanes3(lp1b, b2, hp2b),
                    lanes3(pass, pass, pass),
                    lanes3(pass, pass, pass),
                ]
            }
            Crossover::Complementary => {
                let (hp1a, hp1b) = (BiquadCoefs::highpass_v(fs, f1, q1), BiquadCoefs::highpass_v(fs, f1, q2));
                let (lp2a, lp2b) = (BiquadCoefs::lowpass_v(fs, f2, q1), BiquadCoefs::lowpass_v(fs, f2, q2));
                [
                    lanes3(lp1a, hp1a, hp1a),
                    lanes3(lp1b, hp1b, hp1b),
                    lanes3(pass, lp2a, hp2a),
                    lanes3(pass, lp2b, hp2b),
                ]
            }
        };
        Self {
            stages: [
                Biquad::new(coefs[0]),
                Biquad::new(coefs[1]),
                Biquad::new(coefs[2]),
                Biquad::new(coefs[3]),
            ],
        }
    }

    /// One sample in, the three band samples out (lanes 0, 1, 2), under policy `P` (its
    /// denormal behavior).
    #[inline(always)]
    pub fn tick_p<P: Policy>(&mut self, x: V::Element) -> V {
        let mut v = V::splat(x);
        for s in &mut self.stages {
            v = s.tick_p::<P>(v);
        }
        v
    }

    /// [`tick_p`](Self::tick_p) under [`DefaultAudioPolicy`](crate::policy::DefaultAudioPolicy).
    #[inline(always)]
    pub fn tick(&mut self, x: V::Element) -> V {
        self.tick_p::<crate::policy::DefaultAudioPolicy>(x)
    }

    /// Clears the filter state.
    #[inline(always)]
    pub fn reset(&mut self) {
        for s in &mut self.stages {
            s.reset();
        }
    }
}

/// Writes channel `channel`'s three band sequences for `ir` into `out[b]` (returns the
/// counts): velvet noise at `density` pulses per second over `len` samples, independent
/// per band and channel, each with its band's decay and the IR's onset. Pulse gains
/// `+-sqrt(Td)` (white-noise power), so the level is [`NoiseIr`]'s before its
/// unit-energy normalization.
#[inline(always)]
pub fn band_velvet<V: TranscendentalMath>(
    ir: &NoiseIr<V::Element>,
    density: V::Element,
    len: usize,
    channel: usize,
    out: [&mut [Tap<V::Element>]; 3],
) -> [usize; 3]
where
    V::Element: ToPrimitive,
{
    let fs = V::Element::from_int(ir.sample_rate as thermite::LargeInt);
    let mut counts = [0; 3];
    for (b, taps) in out.into_iter().enumerate() {
        let seed = ir
            .seed
            .wrapping_add((b as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            .wrapping_add(channel as u64 * 0x1_0000);
        let n = velvet(fs / density, len, V::Element::ONE, seed, taps);
        decay::<V>(&mut taps[..n], ir.sample_rate, ir.rt[b]);
        onset::<V>(&mut taps[..n], ir.sample_rate, ir.predelay, ir.onset);
        counts[b] = n;
    }
    counts
}

/// The band-velvet reverb: [`BandSplit`] on the input, then one [`SparseFir`] from the
/// three bands to `C` outputs (tap lists `taps[c][b]`, e.g. from [`band_velvet`]).
pub struct BandVelvet<V, T, const C: usize> {
    /// The three-band crossover on the input.
    pub split: BandSplit<V>,
    /// The tap lists, one input per band.
    pub fir: SparseFir<V, T, 3, C>,
}

impl<V: TranscendentalMath, T: AsRef<[Tap<V::Element>]>, const C: usize> BandVelvet<V, T, C> {
    /// `split`'s three bands into `fir`.
    #[inline(always)]
    pub fn new(split: BandSplit<V>, fir: SparseFir<V, T, 3, C>) -> Self {
        Self { split, fir }
    }
}

impl<V: TranscendentalMath, T: AsRef<[Tap<V::Element>]>, const C: usize> BlockSliceNode<V> for BandVelvet<V, T, C> {
    #[inline(always)]
    fn inputs(&self) -> usize {
        1
    }

    #[inline(always)]
    fn outputs(&self) -> usize {
        C
    }

    #[inline(always)]
    fn block(&self) -> usize {
        self.fir.block()
    }

    #[inline(always)]
    fn buffer_len(&self) -> usize {
        self.fir.buffer_len() + 3 * self.fir.block()
    }

    #[inline(always)]
    fn process_p<P: Policy>(&mut self, buf: &mut [V::Element], input: &[V::Element], output: &mut [V::Element]) {
        let b = self.fir.block();
        assert_eq!(input.len(), b, "input must be one block");
        let (fir_buf, rest) = buf.split_at_mut(self.fir.buffer_len());
        let stage = &mut rest[..3 * b];
        split_frames::<V, P>(&mut self.split, input, stage);
        self.fir.process_p::<P>(fir_buf, stage, output);
    }

    #[inline(always)]
    fn reset(&mut self, buf: &mut [V::Element]) {
        self.split.reset();
        let len = self.fir.buffer_len();
        self.fir.reset(&mut buf[..len]);
    }
}

/// `input` through `split`, as frames `[T][3]` (low, mid, high) in `stage`.
#[thermite::dispatch(V, outline)]
fn split_frames<V: TranscendentalMath, P: Policy>(split: &mut BandSplit<V>, input: &[V::Element], stage: &mut [V::Element]) {
    for n in 0..input.len() {
        let v = split.tick_p::<P>(input[n]);
        for j in 0..3 {
            stage[3 * n + j] = v.extractv(j);
        }
    }
}
