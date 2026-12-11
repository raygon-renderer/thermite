//! Filtered velvet noise (FVN, Valimaki, Holm-Rasmussen, Alary and Lehtonen, "Late
//! reverberation synthesis using filtered velvet noise", Applied Sciences 7(5), 2017).
//!
//! The late response is cut into non-uniform segments (short early, long late: uniform
//! framing flutters). Segment `s` is a velvet sequence over its time span through a
//! coloration filter `G_s / A_s(z)`: an all-pole filter from linear prediction of the
//! target response's segment, with the gain matching the segment's energy. The segment
//! outputs sum into a cascade of Schroeder allpasses `(a + z^-N) / (1 + a z^-N)`
//! (N = 225, 341, 441, 556 at 44.1 kHz, `a = 0.7`) that smooths the sparse pulses.
//!
//! Lanes are segments for the coloration filters (each lane its own coefficients), and the
//! velvet sums run in time lanes ([`SparseFir`], one output per segment).

use thermite::math::policy::Policy;
use thermite::prelude::*;

use thermite_dsp::conv::{SparseFir, Tap};
use thermite_dsp::math::flush;
use thermite_dsp::node::BlockSliceNode;
use crate::reverb::freeverb::FREEVERB_ALLPASSES;
use crate::reverb::scale_44k1;

/// Filtered velvet noise with `C` segments (a multiple of `V::LANES`, with empty segments
/// silent) and coloration filters of order `P`. Mono in, mono out.
pub struct Fvn<V, T, const C: usize, const P: usize> {
    /// The segments' velvet tap lists, one output per segment.
    pub fir: SparseFir<V, T, 1, C>,
    /// `a[k][q]`: coefficient `q + 1` of the segments in vector `k` (`A(z) = 1 + sum
    /// a_q z^-(q+1)`).
    a: [[V; P]; C],
    gain: [V; C],
    /// Past outputs per vector of segments, newest first.
    state: [[V; P]; C],
    /// Allpass delays in samples, and each ring's position.
    allpass: [usize; 4],
    pos: [usize; 4],
}

impl<V: FloatVector, T: AsRef<[Tap<V::Element>]>, const C: usize, const P: usize> Fvn<V, T, C, P> {
    /// A filtered velvet reverb from per-segment velvet taps in `fir` and per-segment
    /// coloration `coefs[s]` (`A_s(z) = 1 + sum coefs[s][q] z^-(q+1)`) and `gains[s]`.
    ///
    /// # Panics
    ///
    /// If `C` is not a multiple of `V::LANES`.
    #[inline(always)]
    pub fn new(
        sample_rate: u32,
        fir: SparseFir<V, T, 1, C>,
        coefs: &[[V::Element; P]; C],
        gains: &[V::Element; C],
    ) -> Self {
        let l = V::LANES;
        assert!(C.is_multiple_of(l), "segments must fill whole vectors");
        let mut a = [[V::ZERO; P]; C];
        let mut gain = [V::ZERO; C];
        for k in 0..C / l {
            for j in 0..l {
                let s = k * l + j;
                for q in 0..P {
                    a[k][q] = a[k][q].insertv(j, coefs[s][q]);
                }
                gain[k] = gain[k].insertv(j, gains[s]);
            }
        }
        let allpass = FREEVERB_ALLPASSES.map(|n| scale_44k1(n, sample_rate).max(1));
        Self {
            fir,
            a,
            gain,
            state: [[V::ZERO; P]; C],
            allpass,
            pos: [0; 4],
        }
    }

    /// Region lengths in buffer order: the FIR's buffer, its output frames, the four
    /// allpass rings (one element per sample).
    #[inline(always)]
    fn lens(&self) -> [usize; 3] {
        let b = self.fir.block();
        [self.fir.buffer_len(), b * C, self.allpass.iter().sum()]
    }
}

impl<V: FloatVector, T: AsRef<[Tap<V::Element>]>, const C: usize, const P: usize> BlockSliceNode<V>
    for Fvn<V, T, C, P>
{
    #[inline(always)]
    fn inputs(&self) -> usize {
        1
    }

    #[inline(always)]
    fn outputs(&self) -> usize {
        1
    }

    #[inline(always)]
    fn block(&self) -> usize {
        self.fir.block()
    }

    #[inline(always)]
    fn buffer_len(&self) -> usize {
        self.lens().iter().sum()
    }

    #[inline(always)]
    fn process_p<P2: Policy>(&mut self, buf: &mut [V::Element], input: &[V::Element], output: &mut [V::Element]) {
        let lens = self.lens();
        let (fir_buf, rest) = buf.split_at_mut(lens[0]);
        let (frames, rest) = rest.split_at_mut(lens[1]);
        let rings = &mut rest[..lens[2]];
        self.fir.process_p::<P2>(fir_buf, input, frames);
        color::<V, T, C, P, P2>(self, frames, rings, output);
    }

    #[inline(always)]
    fn reset(&mut self, buf: &mut [V::Element]) {
        let len = self.buffer_len();
        buf[..len].fill(V::Element::ZERO);
        let fir_len = self.fir.buffer_len();
        self.fir.reset(&mut buf[..fir_len]);
        self.state = [[V::ZERO; P]; C];
        self.pos = [0; 4];
    }
}

/// The coloration filters (one segment per lane), their sum, then the allpasses, over
/// one block. `rings` holds the allpasses' delay lines back to back.
#[thermite::dispatch(V)]
fn color<V: FloatVector, T: AsRef<[Tap<V::Element>]>, const C: usize, const P: usize, P2: Policy>(
    net: &mut Fvn<V, T, C, P>,
    frames: &[V::Element],
    rings: &mut [V::Element],
    output: &mut [V::Element],
) {
    let (l, nv) = (V::LANES, C / V::LANES);
    let a: V = thermite::const_splat!(ratio <V::Element>: 7 / 10);
    for (u, out) in frames.as_chunks::<C>().0.iter().zip(output.iter_mut()) {
        let mut sum = V::ZERO;
        for k in 0..nv {
            // y = G x - sum_q a_q y[n - q - 1]
            let mut y = net.gain[k] * V::from_slice(&u[k * l..][..l]);
            for q in 0..P {
                y = net.a[k][q].nmul_adde(net.state[k][q], y);
            }
            let y = flush::<V, P2>(y);
            for q in (1..P).rev() {
                net.state[k][q] = net.state[k][q - 1];
            }
            if P > 0 {
                net.state[k][0] = y;
            }
            sum += y;
        }
        // Allpass cascade on the mono sum (lane-uniform), Schroeder form:
        // v = x - a z, y = a v + z, z = v delayed N.
        let mut x = V::splat(sum.sum_elements());
        let mut base = 0;
        for s in 0..4 {
            let (n, pos) = (net.allpass[s], net.pos[s]);
            let ring = &mut rings[base..base + n];
            let z = V::splat(ring[pos]);
            let v = flush::<V, P2>(a.nmul_adde(z, x));
            ring[pos] = v.extract::<0>();
            x = a.mul_adde(v, z);
            net.pos[s] = if pos + 1 == n { 0 } else { pos + 1 };
            base += n;
        }
        *out = x.extract::<0>();
    }
}

/// A fitted [`Fvn`]: per-segment velvet taps, coloration coefficients and gains.
#[cfg(feature = "alloc")]
pub struct FvnDesign<E, const C: usize, const P: usize> {
    /// Velvet taps per segment.
    pub taps: [alloc::vec::Vec<Tap<E>>; C],
    /// Coloration coefficients per segment, `a_q` of `A(z) = 1 + sum a_q z^-(q+1)`.
    pub coefs: [[E; P]; C],
    /// Gain per segment.
    pub gains: [E; C],
}

/// Fits `C` segments to the late part of `target` (from sample `start` to its end):
/// segment durations grow by 1.25x, each segment's velvet density runs linearly from
/// `density[0]` to `density[1]` pulses per second across the response, its coloration
/// is the linear predictor ([`lpc`](thermite_dsp::lpc::lpc)) of the target segment, and its
/// gain matches the target segment's energy to the energy of its own pulses through
/// `1 / A(z)` over the segment.
///
/// # Panics
///
/// If `start` is not before the end of `target`.
#[cfg(feature = "alloc")]
pub fn fit<E: FloatElement + num_traits::ToPrimitive, const C: usize, const P: usize>(
    target: &[E],
    sample_rate: u32,
    start: usize,
    density: [E; 2],
    seed: u64,
) -> FvnDesign<E, C, P> {
    use alloc::vec;
    assert!(start < target.len(), "start inside the target");
    let span = target.len() - start;
    // Segment boundaries: durations d, 1.25 d, 1.25^2 d, ... summing to `span`.
    let r = const { E::ConstRatio::<5, 4>::VALUE };
    let mut total = E::ZERO;
    let mut w = E::ONE;
    for _ in 0..C {
        total = total + w;
        w = w * r;
    }
    let spanf = E::from_int(span as thermite::LargeInt);
    let mut bounds = [0usize; 65];
    assert!(C < bounds.len(), "at most 64 segments");
    let (mut acc, mut w) = (E::ZERO, E::ONE);
    for s in 0..C {
        acc = acc + w;
        w = w * r;
        bounds[s + 1] = start + (spanf * acc / total).to_usize().expect("finite bound").min(span);
    }
    bounds[0] = start;
    bounds[C] = target.len();

    let fs = E::from_int(sample_rate as thermite::LargeInt);
    let mut design = FvnDesign {
        taps: core::array::from_fn(|_| vec::Vec::new()),
        coefs: [[E::ZERO; P]; C],
        gains: [E::ZERO; C],
    };
    for s in 0..C {
        let (b0, b1) = (bounds[s], bounds[s + 1]);
        if b1 <= b0 {
            continue;
        }
        let seg = &target[b0..b1];
        let a = thermite_dsp::lpc::lpc::<E, P>(seg).a;
        // Density at the segment's middle.
        let mid = E::from_int(((b0 + b1) / 2 - start) as thermite::LargeInt) / spanf;
        let td = fs / (density[0] + (density[1] - density[0]) * mid);
        let td = if td > E::ONE { td } else { E::ONE };
        let mut taps = vec![
            Tap {
                delay: 0,
                gain: E::ZERO
            };
            super::pulse_count(td, b1 - b0)
        ];
        let n = super::velvet(
            td,
            b1 - b0,
            E::ONE,
            seed.wrapping_add(s as u64 * 0x5851_F42D),
            &mut taps,
        );
        taps.truncate(n);
        // Synthesized segment: +-1 pulses through 1 / A(z).
        let mut x = vec![E::ZERO; b1 - b0];
        for t in &taps {
            x[t.delay as usize] = if t.gain > E::ZERO { E::ONE } else { -E::ONE };
        }
        let mut synth = E::ZERO;
        let mut past = [E::ZERO; P];
        for &v in &x {
            let mut y = v;
            for q in 0..P {
                y = y - a[q] * past[q];
            }
            for q in (1..P).rev() {
                past[q] = past[q - 1];
            }
            if P > 0 {
                past[0] = y;
            }
            synth = synth + y * y;
        }
        let mut energy = E::ZERO;
        for &v in seg {
            energy = energy + v * v;
        }
        let gain = if synth > E::ZERO {
            E::sqrt(energy / synth)
        } else {
            E::ZERO
        };
        for t in &mut taps {
            t.delay += b0 as u32;
            t.gain = if t.gain > E::ZERO { E::ONE } else { -E::ONE };
        }
        design.taps[s] = taps;
        design.coefs[s] = a;
        design.gains[s] = gain;
    }
    design
}
