//! The interleaved velvet noise reverberator (IVN, Valimaki and Prawda, "Late-reverberation
//! synthesis using interleaved velvet-noise sequences", IEEE/ACM TASLP 29, 2021).
//!
//! `M = 4` branches. Branch `i` is an extended velvet sequence (grid `M Td`, pulses in
//! the first `1 / M` of each cell) of `C_i` pulses, so `L_i = C_i M Td` samples long,
//! repeated by a feedback loop of `L_i` samples with a loop filter for the band decay
//! times. The branches start `Td` apart, so their pulses interleave without colliding
//! into one velvet sequence of grid `Td`. The right channel interleaves them in the
//! reverse order (the paper's decorrelation).
//!
//! Both steps are linear, so each branch's start offset folds into its pulse delays:
//! one [`SparseFir`] (time lanes) writes the 8 branch-channel signals as frames, and
//! the 8 feedback loops run with one loop per lane.
//!
//! Departure: the paper steps the gain once per period (with "segmented steps" for
//! short decays). Here the pulses inside a period also carry the mid band's decay, so
//! the mid band decays smoothly with no steps.

use num_traits::{NumCast, ToPrimitive};
use thermite::math::TranscendentalMath;
use thermite::math::policy::Policy;
use thermite::prelude::*;

use super::{decay, velvet};
use thermite_dsp::conv::{SparseFir, Tap};
use thermite_dsp::math::{flush, int};
use thermite_dsp::node::BlockSliceNode;
use crate::reverb::hadamard_lines::Lines;
use crate::reverb::{Section, absorption};

/// Branches per channel.
pub const BRANCHES: usize = 4;
/// Branch-channel signals: left branches 0..4, right 4..8.
pub const LOOPS: usize = 2 * BRANCHES;

/// Settings of an [`Ivn`].
#[derive(Debug, Clone, Copy)]
pub struct IvnParams<E> {
    /// Grid of the interleaved sequence in samples (20 gives 2400 pulses per second at
    /// 48 kHz).
    pub td: E,
    /// Pulses per branch period, distinct primes (the paper: 97, 101, 103, 107).
    pub primes: [u32; BRANCHES],
    /// Low, mid and high bands' 60 dB decay times in seconds.
    pub rt: [E; 3],
    /// Low / mid and mid / high crossover frequencies in Hz.
    pub xover: [E; 2],
    /// Seed of the pulse positions and signs. Branch `i` derives its own.
    pub seed: u64,
}

impl<E: FloatElement> IvnParams<E> {
    /// The paper's branches (97, 101, 103, 107 pulses at grid 20: periods of 162 to 178 ms
    /// at 48 kHz, past the ~110 ms where repetition becomes audible) with band decays `rt`
    /// and crossovers at 500 Hz and 4 kHz.
    #[inline(always)]
    pub fn new(rt: [E; 3]) -> Self {
        Self {
            td: const { E::ConstInt::<20>::VALUE },
            primes: [97, 101, 103, 107],
            rt,
            xover: [
                const { E::ConstInt::<500>::VALUE },
                const { E::ConstInt::<4000>::VALUE },
            ],
            seed: 0,
        }
    }
}

/// Period of branch `i` in samples: `C_i M Td`, rounded.
#[inline(always)]
fn period<E: FloatElement + ToPrimitive>(params: &IvnParams<E>, i: usize) -> usize {
    let m = E::from_int(BRANCHES as thermite::LargeInt);
    E::floor(
        E::from_int(params.primes[i] as thermite::LargeInt) * m * params.td + const { E::ConstRatio::<1, 2>::VALUE },
    )
    .to_usize()
    .expect("finite period")
}

/// Writes the 8 branch-channel pulse lists into `out[j]` (left branch `i` is `j = i`,
/// right is `j = 4 + i`, each needing `primes[i]` slots, and returns the counts): branch
/// `i`'s extended velvet sequence, delayed `i Td` on the left and `(3 - i) Td` on the
/// right, with the mid band's decay.
#[inline(always)]
pub fn ivn_taps<V: TranscendentalMath>(
    params: &IvnParams<V::Element>,
    sample_rate: u32,
    out: [&mut [Tap<V::Element>]; LOOPS],
) -> [usize; LOOPS]
where
    V::Element: ToPrimitive,
{
    let m = V::Element::from_int(BRANCHES as thermite::LargeInt);
    let mut counts = [0; LOOPS];
    for (j, taps) in out.into_iter().enumerate() {
        let i = j % BRANCHES;
        let shift = if j < BRANCHES { i } else { BRANCHES - 1 - i };
        let seed = params.seed.wrapping_add(i as u64 * 0x9E37_79B9);
        let n = velvet(m * params.td, period(params, i), V::Element::ONE / m, seed, taps);
        let offset = V::Element::floor(
            V::Element::from_int(shift as thermite::LargeInt) * params.td
                + const { <V::Element as FloatElement>::ConstRatio::<1, 2>::VALUE },
        )
        .to_u32()
        .expect("offset fits");
        // Each branch carries a quarter of the sequence's pulses: scale to the full
        // sequence's gain (`velvet` used the branch grid `M Td`).
        let g = V::Element::sqrt(V::Element::ONE / m);
        for t in &mut taps[..n] {
            t.delay += offset;
            t.gain = t.gain * g;
        }
        decay::<V>(&mut taps[..n], sample_rate, params.rt[1]);
        counts[j] = n;
    }
    counts
}

/// The IVN: [`ivn_taps`] lists in a [`SparseFir`], then one feedback loop per
/// branch-channel (`y = u + A_i(z) y[n - L_i]`, `A_i` the 3-band loop filter for `L_i`),
/// one loop per lane. Mono in, stereo out.
///
/// `V::LANES` must divide 8 (use 8-lane vectors on AVX-512 as well).
pub struct Ivn<V: FloatVectorWithBits, T> {
    /// The branch-channel tap lists, one output per loop.
    pub fir: SparseFir<V, T, 1, LOOPS>,
    /// Loop length per lane, `LOOPS / LANES` vectors used.
    len: [V::Bits; LOOPS],
    lo: [Section<V>; LOOPS],
    hi: [Section<V>; LOOPS],
    /// The loop ring, rows of `LOOPS` elements below 2^31 in all; the gathers trust it.
    ring: Lines,
    /// Write counter, masked to a row of the ring where used.
    i: usize,
}

impl<V: FloatVectorWithBits + TranscendentalMath, T: AsRef<[Tap<V::Element>]>> Ivn<V, T>
where
    <V::Bits as GenericVector>::Element: NumCast,
    V::Element: ToPrimitive,
{
    /// The loops for `params` at `sample_rate` around `fir` (built from [`ivn_taps`]).
    ///
    /// # Panics
    ///
    /// If `V::LANES` does not divide 8, or the longest loop needs a ring of 2^31
    /// elements or more (32-bit gather indices).
    #[inline(always)]
    pub fn new(params: &IvnParams<V::Element>, sample_rate: u32, fir: SparseFir<V, T, 1, LOOPS>) -> Self {
        let l = V::LANES;
        assert!(LOOPS.is_multiple_of(l), "V::LANES must divide 8");
        let fs = V::splat(V::Element::from_int(sample_rate as thermite::LargeInt));
        let mut len = [V::Bits::splat(int(1)); LOOPS];
        let mut lo = [Section::IDENTITY; LOOPS];
        let mut hi = [Section::IDENTITY; LOOPS];
        let mut longest = 0;
        for k in 0..LOOPS / l {
            let mut m = V::ZERO;
            for j in 0..l {
                let p = period(params, (k * l + j) % BRANCHES);
                longest = longest.max(p);
                len[k] = len[k].insertv(j, int(p as u32));
                m = m.insertv(j, V::Element::from_int(p as thermite::LargeInt));
            }
            (lo[k], hi[k]) = absorption(m, fs, params.rt, params.xover);
        }
        // Below 2^31 elements (proved in `hadamard_lines`), so the gathers' 32-bit
        // indices and the `as u32` loop lengths above are exact.
        let Some(ring) = Lines::new(LOOPS, longest.saturating_add(1), 0) else {
            panic!("the loop ring must stay below 2^31 elements");
        };
        Self {
            fir,
            len,
            lo,
            hi,
            ring,
            i: 0,
        }
    }

    /// Region lengths in buffer order: the FIR's buffer, the loop ring, the FIR's
    /// output frames.
    #[inline(always)]
    fn lens(&self) -> [usize; 3] {
        [self.fir.buffer_len(), self.ring.end(), self.fir.block().saturating_mul(LOOPS)]
    }
}

impl<V: FloatVectorWithBits + TranscendentalMath, T: AsRef<[Tap<V::Element>]>> BlockSliceNode<V> for Ivn<V, T>
where
    <V::Bits as GenericVector>::Element: NumCast,
    V::Bits: VectorIndices<V>,
    V::Element: ToPrimitive,
{
    #[inline(always)]
    fn inputs(&self) -> usize {
        1
    }

    #[inline(always)]
    fn outputs(&self) -> usize {
        2
    }

    #[inline(always)]
    fn block(&self) -> usize {
        self.fir.block()
    }

    #[inline(always)]
    fn buffer_len(&self) -> usize {
        let [a, b, c] = self.lens();
        a.saturating_add(b).saturating_add(c)
    }

    #[inline(always)]
    fn process_p<P: Policy>(&mut self, buf: &mut [V::Element], input: &[V::Element], output: &mut [V::Element]) {
        let (b, lens) = (self.fir.block(), self.lens());
        assert_eq!(output.len(), 2 * b, "output must be one block of stereo frames");
        let (fir_buf, rest) = buf.split_at_mut(lens[0]);
        let (ring, rest) = rest.split_at_mut(lens[1]);
        let frames = &mut rest[..lens[2]];
        self.fir.process_p::<P>(fir_buf, input, frames);
        loops::<V, T, P>(self, ring, frames, output);
    }

    #[inline(always)]
    fn reset(&mut self, buf: &mut [V::Element]) {
        let len = self.buffer_len();
        buf[..len].fill(V::Element::ZERO);
        let fir_len = self.fir.buffer_len();
        self.fir.reset(&mut buf[..fir_len]);
        for k in 0..LOOPS {
            self.lo[k].s = V::ZERO;
            self.hi[k].s = V::ZERO;
        }
        self.i = 0;
    }
}

/// The feedback loops over one block: `frames` holds each sample's 8 branch-channel
/// inputs. Writes stereo frames (left = loops 0..4, right = 4..8).
#[thermite::dispatch(V)]
fn loops<V, T, P: Policy>(
    net: &mut Ivn<V, T>,
    ring: &mut [V::Element],
    frames: &[V::Element],
    output: &mut [V::Element],
) where
    V: FloatVectorWithBits + TranscendentalMath,
    T: AsRef<[Tap<V::Element>]>,
    <V::Bits as GenericVector>::Element: NumCast,
    V::Bits: VectorIndices<V>,
    V::Element: ToPrimitive,
{
    let (l, nv) = (V::LANES, LOOPS / V::LANES);
    // Gather indices are masked rows times 8 plus a lane below 8: inside the ring's
    // `end()` elements (below 2^31, proved in `hadamard_lines`).
    assert!(ring.len() >= net.ring.end(), "malformed loop ring");
    let mut y = [V::ZERO; LOOPS];
    for (u, out) in frames.as_chunks::<LOOPS>().0.iter().zip(output.as_chunks_mut::<2>().0) {
        for k in 0..nv {
            let idx = net.ring.indices::<V>(net.i, k, net.len[k]);
            // SAFETY: indices are below `end() <= ring.len()` (asserted above).
            let delayed = unsafe { <V::Bits as VectorIndices<V>>::gather_ptr(ring.as_ptr(), idx) };
            y[k] = flush::<V, P>(V::from_slice(&u[k * l..][..l]) + net.hi[k].tick::<P>(net.lo[k].tick::<P>(delayed)));
        }
        let at = net.ring.row(net.i);
        for k in 0..nv {
            y[k].copy_to_slice(&mut ring[at + k * l..][..l]);
        }
        let (mut left, mut right) = (V::Element::ZERO, V::Element::ZERO);
        for j in 0..BRANCHES {
            left = left + y[j / l].extractv(j % l);
            right = right + y[(BRANCHES + j) / l].extractv((BRANCHES + j) % l);
        }
        (out[0], out[1]) = (left, right);
        net.i = net.i.wrapping_add(1);
    }
}
