//! Multichannel partitioned-block frequency-domain adaptive filter (several references,
//! one desired signal).

use core::marker::PhantomData;

use thermite::math::policy::Policy;
use thermite::prelude::*;

use super::Constraint;
use super::gram_layout::GramLayout;
use super::fdaf::{add, conj_mul, mac, normalize, project, regions, scale, two_filter};
use crate::conv::FftBackend;
use crate::node::BlockSliceNode;

/// The step size of each frequency bin and channel of a [`McFdaf`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum McNormalization {
    /// A fixed step `mu` on every bin and channel: with [`Constraint::Full`] this is
    /// multichannel block LMS.
    None,
    /// Each channel normalized by its own bin power, `mu / (C P S_cc / 2 + delta)` (the
    /// diagonal of the cross-power matrix only). Exact for mutually uncorrelated
    /// references. Strongly correlated ones (stereo echo cancellation) converge slowly
    /// along the directions in which the channels differ.
    Diagonal,
    /// The whole per-bin `C x C` cross-power matrix, `mu (C P S / 2 + delta I)^{-1}`: the
    /// cross-channel coherence is removed bin by bin (Buchner, Benesty, Kellermann 2003),
    /// so correlated references converge as fast as uncorrelated ones. Costs a `C x C`
    /// Hermitian inversion per bin per block and a `C x C` product per bin per partition.
    Full,
}

/// A multichannel partitioned-block frequency-domain adaptive filter (H. Buchner, J.
/// Benesty, W. Kellermann, "Multichannel frequency-domain adaptive filtering with
/// application to multichannel acoustic echo cancellation", in J. Benesty, Y. Huang
/// (eds.), "Adaptive Signal Processing: Applications to Real-World Problems",
/// Springer, 2003): `C` reference channels `x_c`, each through its own adaptive FIR of
/// `M = P B` taps (`P` partitions of `B`), summed into one estimate of the desired
/// signal `d`. Stereo (or multichannel) acoustic echo cancellation is the case in
/// point: two loudspeaker signals, one microphone.
///
/// A [`BlockSliceNode`] with `C + 1` inputs per frame (`x_1, ..., x_C, d`) and two
/// outputs (error `e = d - y`, estimate `y`). Every block of `B` frames runs the
/// single-channel [`Fdaf`](super::Fdaf) steps per channel: a frequency-domain delay
/// line of `P` input spectra per channel, `y` the overlap-save output of `sum_c sum_p
/// W_{c,p} X_{c,-p}`, the error spectrum `E` (zero-padded in front), and the update
///
/// ```math
/// W_{c,p} \mathrel{+}= \mathcal{G}\Big[\sum_{c'} K_{c c'} \, \overline{X_{c',-p}} \, E\Big]
/// ```
///
/// per bin, with `G` the [`Constraint`] (projection onto the first `B` taps) and `K` the
/// [`McNormalization`]: `mu I`, `mu` over each channel's power, or `mu` times the
/// inverse of the regularized cross-power matrix
///
/// ```math
/// S_k = \beta S_k + (1 - \beta) \overline{x_k} x_k^T, \qquad
/// K_k = \mu \left(\frac{C P}{2 (1 - \beta^n)} S_k + \delta I\right)^{-1}
/// ```
///
/// (`x_k` the newest input spectra of all channels at bin `k`, bias-corrected over the
/// `n` blocks so far). The scale `C P / 2` makes the normalizer estimate the power of
/// the stacked `C M`-tap regressor, so `mu` has the units of NLMS on that regressor
/// (`0 < mu < 2`, near 1 fastest) for both normalizations. With `C = 1` both equal
/// [`Normalization::PerBin`](super::Normalization::PerBin) of the single-channel filter.
/// The inversion is Gauss-Jordan elimination without pivoting (stable for a Hermitian
/// positive definite matrix), with every pivot floored at `sqrt(epsilon)` times the
/// trace: a relative regularization that leaves directions holding less than that
/// share of the power uninverted, so that a rank-deficient estimate (the first blocks,
/// collinear references) neither amplifies rounding into a full-size step nor
/// overflows with `delta = 0`. Bins that have never seen power take no step.
///
/// With [`Constraint::Full`] the update is exact gradient descent on the time-domain
/// taps: block LMS for [`McNormalization::None`]. Weights live in the buffer and survive
/// [`reset`](BlockSliceNode::reset). Cost per block: `C + 2 + 2 C P_c` FFTs of size `2B`
/// (`P_c` partitions constrained per block) and `O(C P B)` elementwise work, plus `O(C^2
/// P B)` (and `O(C^3 B)` for the inversion) with [`McNormalization::Full`].
pub struct McFdaf<V: FloatVector, F> {
    fft: F,
    block: usize,
    parts: usize,
    channels: usize,
    /// Bins per spectrum, `B + 1` rounded up to whole vectors. The padding stays zero.
    bins: usize,
    slot: usize,
    turn: usize,
    constraint: Constraint,
    normalization: McNormalization,
    mu: V::Element,
    beta: V::Element,
    delta: V::Element,
    /// Weight of the recursive power average so far, `1 - beta^n`.
    norm: V::Element,
    foreground: bool,
    /// Smoothed block error energies of the background and foreground filters.
    energy_b: V::Element,
    energy_f: V::Element,
    /// Consecutive blocks the background beat the foreground.
    better: usize,
    _v: PhantomData<V>,
}

const WINDOW: usize = 0;
const FDL: usize = 1;
const WEIGHTS: usize = 2;
const POWER: usize = 3;
const INV: usize = 4;
const ACC: usize = 5;
const ERR: usize = 6;
const GRAD: usize = 7;
const GRAD2: usize = 8;
const TIME: usize = 9;
const FORE: usize = 10;
const REGIONS: usize = 11;

impl<V: FloatVector, F: FftBackend<V::Element>> McFdaf<V, F> {
    /// Consecutive better blocks before the background is copied to the foreground.
    pub const HOLD: usize = 5;

    /// A filter of `channels` references and `len` taps per channel (rounded up to whole
    /// partitions of `block`), all zero, with the given constraint, normalization and
    /// step `mu`. `fft` must have length `2 * block`. The power average's time constant
    /// defaults to `max(2P, 4)` blocks and the regularization `delta` to `C M` times the
    /// element's machine epsilon (see [`set_regularization`](Self::set_regularization)).
    ///
    /// # Panics
    ///
    /// If `channels`, `block` or `len` is zero or `fft.len() != 2 * block`.
    // RULE ZERO: construction only; names `V` for its lane count, scalar element math.
    pub fn new(
        fft: F,
        channels: usize,
        block: usize,
        len: usize,
        constraint: Constraint,
        normalization: McNormalization,
        mu: V::Element,
    ) -> Self {
        assert!(channels > 0 && block > 0 && len > 0, "channels, block and len must be nonzero");
        assert_eq!(fft.len(), 2 * block, "FFT length must be twice the block");
        let parts = len.div_ceil(block);
        let bins = (block + 1).div_ceil(V::LANES) * V::LANES;
        let int = |n: usize| V::Element::from_int(n as thermite::LargeInt);
        Self {
            fft,
            block,
            parts,
            channels,
            bins,
            slot: 0,
            turn: 0,
            constraint,
            normalization,
            mu,
            beta: V::Element::ONE - V::Element::ONE / int((2 * parts).max(4)),
            delta: V::Element::EPSILON * int(channels * parts * block),
            norm: V::Element::ZERO,
            foreground: false,
            energy_b: V::Element::ZERO,
            energy_f: V::Element::ZERO,
            better: 0,
            _v: PhantomData,
        }
    }

    /// Reference channels `C`.
    #[inline(always)]
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Partitions `P` per channel.
    #[inline(always)]
    pub fn parts(&self) -> usize {
        self.parts
    }

    /// Taps per channel, `M = P B`.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.parts * self.block
    }

    /// Always `false`: [`new`](Self::new) rejects zero taps.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.parts == 0
    }

    /// Sets the step size (`0` freezes the weights).
    #[inline(always)]
    pub fn set_step(&mut self, mu: V::Element) {
        self.mu = mu;
    }

    /// Sets the forgetting factor `beta` of the cross-power average (`0 <= beta < 1`).
    ///
    /// # Panics
    ///
    /// If `beta` is outside `[0, 1)`.
    #[inline(always)]
    pub fn set_power_smoothing(&mut self, beta: V::Element) {
        assert!(beta >= V::Element::ZERO && beta < V::Element::ONE, "beta must be in [0, 1)");
        self.beta = beta;
    }

    /// Sets the regularization `delta` added to the normalizer's diagonal (units of the
    /// stacked regressor power `C M sigma_x^2`).
    #[inline(always)]
    pub fn set_regularization(&mut self, delta: V::Element) {
        self.delta = delta;
    }

    #[inline(always)]
    fn lens(&self) -> [usize; REGIONS] {
        let (c, bins) = (self.channels, self.bins);
        let line = self.parts * 2 * bins;
        let mut lens = [0; REGIONS];
        lens[WINDOW] = c * 2 * self.block;
        lens[FDL] = c * line;
        lens[WEIGHTS] = c * line;
        let (power, inv, err, grad2) = match self.normalization {
            McNormalization::None => (0, 0, 2 * bins, 0),
            McNormalization::Diagonal => (c * bins, 0, c * 2 * bins, 0),
            McNormalization::Full => (c * c * 2 * bins, c * c * 2 * bins, 2 * bins, c * 2 * bins),
        };
        lens[POWER] = power;
        lens[INV] = inv;
        lens[ACC] = 2 * bins;
        lens[ERR] = err;
        lens[GRAD] = c * 2 * bins;
        lens[GRAD2] = grad2;
        lens[TIME] = 2 * self.block;
        lens[FORE] = if self.foreground { c * line } else { 0 };
        lens
    }

    /// Loads channel `channel`'s time-domain taps (at most `len()`), the rest zero, into
    /// the adaptive filter (and the foreground, if any).
    ///
    /// # Panics
    ///
    /// If `taps` is too long or `channel` is out of range.
    // RULE ZERO: element copies and FFT backend calls; no `V` arithmetic.
    pub fn set_weights(&mut self, buf: &mut [V::Element], channel: usize, taps: &[V::Element]) {
        let (b, bins) = (self.block, self.bins);
        assert!(taps.len() <= self.len() && channel < self.channels, "too many taps or channel out of range");
        let line = self.parts * 2 * bins;
        let [_, _, w, _, _, _, _, _, _, time, fore] = regions(buf, self.lens());
        let w = &mut w[channel * line..][..line];
        for p in 0..self.parts {
            time.fill(V::Element::ZERO);
            let t = &taps[(p * b).min(taps.len())..((p + 1) * b).min(taps.len())];
            time[..t.len()].copy_from_slice(t);
            let (re, im) = w[p * 2 * bins..][..2 * bins].split_at_mut(bins);
            self.fft.forward(time, re, im);
        }
        if self.foreground {
            fore[channel * line..][..line].copy_from_slice(w);
        }
    }

    /// Channel `channel`'s time-domain taps of the adaptive (background) filter into
    /// `out` (`len()` elements): the first `B` samples of each partition's inverse
    /// transform (under constraints other than [`Constraint::Full`] the circular-wrap
    /// taps in the last `B` are not reported).
    ///
    /// # Panics
    ///
    /// If `out.len() != len()` or `channel` is out of range.
    // RULE ZERO: forwards to `read_weights`; no `V` arithmetic.
    pub fn weights(&mut self, buf: &mut [V::Element], channel: usize, out: &mut [V::Element]) {
        self.read_weights(buf, channel, out, false);
    }

    /// [`weights`](Self::weights) of the foreground filter.
    ///
    /// # Panics
    ///
    /// If there is no foreground filter, `out.len() != len()` or `channel` is out of
    /// range.
    // RULE ZERO: forwards to `read_weights`; no `V` arithmetic.
    pub fn foreground_weights(&mut self, buf: &mut [V::Element], channel: usize, out: &mut [V::Element]) {
        assert!(self.foreground, "no foreground filter");
        self.read_weights(buf, channel, out, true);
    }

    // RULE ZERO: inverse FFTs and a scalar element scale; no `V` arithmetic.
    fn read_weights(&mut self, buf: &mut [V::Element], channel: usize, out: &mut [V::Element], fg: bool) {
        let (b, bins) = (self.block, self.bins);
        assert!(out.len() == self.len() && channel < self.channels, "out must hold len() taps");
        let line = self.parts * 2 * bins;
        let [_, _, w, _, _, _, _, _, _, time, fore] = regions(buf, self.lens());
        let w = if fg { fore } else { w };
        let w = &w[channel * line..][..line];
        let inv = V::Element::ONE / V::Element::from_int((2 * b) as thermite::LargeInt);
        for p in 0..self.parts {
            let (re, im) = w[p * 2 * bins..][..2 * bins].split_at(bins);
            self.fft.inverse(re, im, time);
            for (o, t) in out[p * b..][..b].iter_mut().zip(&time[..b]) {
                *o = *t * inv;
            }
        }
    }

    /// Adds a foreground filter (K. Ochiai, T. Araseki, T. Ogihara, "Echo canceler with
    /// two echo path models", IEEE Trans. Communications 25(6), 1977), with the same
    /// copy rules as [`Fdaf::with_foreground`](super::Fdaf::with_foreground): the
    /// adaptive filter runs in the background and is copied to the foreground after
    /// [`HOLD`](Self::HOLD) consecutive better blocks, and reset to it when its smoothed
    /// error energy exceeds four times the foreground's. The outputs are then the
    /// foreground's. Call before sizing the buffer.
    #[inline(always)]
    pub fn with_foreground(mut self) -> Self {
        self.foreground = true;
        self
    }
}

#[cfg(feature = "realfft")]
impl<V: FloatVector> McFdaf<V, crate::conv::RealFft<V::Element>>
where
    V::Element: realfft::FftNum,
{
    /// [`new`](Self::new) with its transform planned here: a
    /// [`RealFft`](crate::conv::RealFft) of length `2 * block`.
    ///
    /// # Panics
    ///
    /// As [`new`](Self::new).
    // RULE ZERO: construction only; forwards to `new`.
    pub fn with_real_fft(
        channels: usize,
        block: usize,
        len: usize,
        constraint: Constraint,
        normalization: McNormalization,
        mu: V::Element,
    ) -> Self {
        Self::new(crate::conv::RealFft::new(2 * block), channels, block, len, constraint, normalization, mu)
    }
}

impl<V: FloatVector, F: FftBackend<V::Element>> BlockSliceNode<V> for McFdaf<V, F> {
    #[inline(always)]
    fn inputs(&self) -> usize {
        self.channels + 1
    }

    #[inline(always)]
    fn outputs(&self) -> usize {
        2
    }

    #[inline(always)]
    fn block(&self) -> usize {
        self.block
    }

    #[inline(always)]
    fn buffer_len(&self) -> usize {
        self.lens().iter().sum()
    }

    // RULE ZERO: per-block driver; the bin loops are dispatched kernels (`mac`, `scale`,
    // `normalize`, ...), the rest is FFT backend calls, splats of scalar parameters and
    // scalar element loops over one block.
    fn process_p<P: Policy>(&mut self, buf: &mut [V::Element], input: &[V::Element], output: &mut [V::Element]) {
        let (b, bins, parts, ch) = (self.block, self.bins, self.parts, self.channels);
        let frame = ch + 1;
        assert_eq!(input.len(), frame * b, "input must be one block of (x_1, ..., x_C, d) frames");
        assert_eq!(output.len(), 2 * b, "output must be one block of (e, y) frames");
        let line = parts * 2 * bins;
        let [window, fdl, w, power, inv, acc, err, grad, grad2, time, fore] = regions(buf, self.lens());
        let inv_n = V::Element::ONE / V::Element::from_int((2 * b) as thermite::LargeInt);

        let slot = self.slot;
        for c in 0..ch {
            let win = &mut window[c * 2 * b..][..2 * b];
            win.copy_within(b.., 0);
            for t in 0..b {
                win[b + t] = input[frame * t + c];
            }
            let (xr, xi) = fdl[c * line + slot * 2 * bins..][..2 * bins].split_at_mut(bins);
            self.fft.forward(win, xr, xi);
        }

        mac::<V>(fdl, w, acc, slot, parts, bins, ch);
        {
            let (re, im) = acc.split_at(bins);
            self.fft.inverse(re, im, time);
        }
        let mut eb = V::Element::ZERO;
        for t in 0..b {
            let y = time[b + t] * inv_n;
            let e = input[frame * t + ch] - y;
            time[b + t] = e;
            output[2 * t] = e;
            output[2 * t + 1] = y;
            eb = eb + e * e;
        }

        if self.foreground {
            mac::<V>(fdl, fore, acc, slot, parts, bins, ch);
            // `grad` (at least `2 bins >= 2B` elements) is idle until the update.
            let yt = &mut grad[..2 * b];
            {
                let (re, im) = acc.split_at(bins);
                self.fft.inverse(re, im, yt);
            }
            let mut ef = V::Element::ZERO;
            for t in 0..b {
                let y = yt[b + t] * inv_n;
                let e = input[frame * t + ch] - y;
                output[2 * t] = e;
                output[2 * t + 1] = y;
                ef = ef + e * e;
            }
            if two_filter(&mut self.energy_b, &mut self.energy_f, &mut self.better, Self::HOLD, w, fore, eb, ef) {
                // The restored weights step on their own error, not the discarded ones'.
                for t in 0..b {
                    time[b + t] = output[2 * t];
                }
            }
        }

        if self.mu != V::Element::ZERO {
            time[..b].fill(V::Element::ZERO);
            {
                let (re, im) = err[..2 * bins].split_at_mut(bins);
                self.fft.forward(time, re, im);
            }
            let mu = V::splat(self.mu);
            let beta = self.beta;
            if self.normalization != McNormalization::None {
                self.norm = beta * self.norm + (V::Element::ONE - beta);
            }
            let int = |n: usize| V::Element::from_int(n as thermite::LargeInt);
            let cscale = int(ch * parts) * V::Element::FRAC_1_2 / self.norm;
            match self.normalization {
                McNormalization::None => scale::<V>(&mut err[..2 * bins], mu),
                McNormalization::Diagonal => {
                    let (e0, rest) = err.split_at_mut(2 * bins);
                    for c in (1..ch).rev() {
                        rest[(c - 1) * 2 * bins..][..2 * bins].copy_from_slice(e0);
                    }
                    for (c, ec) in core::iter::once(e0).chain(rest.chunks_exact_mut(2 * bins)).enumerate() {
                        normalize::<V>(
                            &fdl[c * line + slot * 2 * bins..][..2 * bins],
                            &mut power[c * bins..][..bins],
                            ec,
                            bins,
                            V::splat(beta),
                            mu,
                            V::splat(cscale),
                            V::splat(self.delta),
                        );
                    }
                }
                McNormalization::Full => {
                    cross_power::<V>(fdl, power, slot, parts, bins, ch, V::splat(beta));
                    invert::<V>(power, inv, bins, ch, V::splat(cscale), V::splat(self.delta), mu);
                }
            }

            let diag = self.normalization == McNormalization::Diagonal;
            let mut s = slot;
            for p in 0..parts {
                for c in 0..ch {
                    let x = &fdl[c * line + s * 2 * bins..][..2 * bins];
                    let e = if diag { &err[c * 2 * bins..][..2 * bins] } else { &err[..2 * bins] };
                    conj_mul::<V>(x, e, &mut grad[c * 2 * bins..][..2 * bins], bins);
                }
                let g = if self.normalization == McNormalization::Full {
                    mat_vec::<V>(inv, grad, grad2, bins, ch);
                    &mut *grad2
                } else {
                    &mut *grad
                };
                for c in 0..ch {
                    let gc = &mut g[c * 2 * bins..][..2 * bins];
                    let wp = &mut w[c * line + p * 2 * bins..][..2 * bins];
                    match self.constraint {
                        Constraint::Full => {
                            project(&mut self.fft, gc, time, bins, b);
                            add::<V>(wp, gc);
                        }
                        Constraint::Alternating => {
                            add::<V>(wp, gc);
                            if p == self.turn {
                                project(&mut self.fft, wp, time, bins, b);
                            }
                        }
                        Constraint::None => add::<V>(wp, gc),
                    }
                }
                s = if s == 0 { parts - 1 } else { s - 1 };
            }
            self.turn = if self.turn + 1 == parts { 0 } else { self.turn + 1 };
        }
        self.slot = if slot + 1 == parts { 0 } else { slot + 1 };
    }

    // RULE ZERO: element fills only; no `V` arithmetic.
    fn reset(&mut self, buf: &mut [V::Element]) {
        let [window, fdl, _, power, inv, acc, err, grad, grad2, time, _] = regions(buf, self.lens());
        for r in [window, fdl, power, inv, acc, err, grad, grad2, time] {
            r.fill(V::Element::ZERO);
        }
        self.slot = 0;
        self.turn = 0;
        self.norm = V::Element::ZERO;
        self.energy_b = V::Element::ZERO;
        self.energy_f = V::Element::ZERO;
        self.better = 0;
    }
}

/// Entry `e` of a list of `[re; bins][im; bins]` spectra, as its two halves.
#[inline(always)]
#[thermite::no_panic]
fn spectrum<E>(x: &[E], e: usize, bins: usize) -> Option<(&[E], &[E])> {
    x.get(e * 2 * bins..)?.get(..2 * bins)?.split_at_checked(bins)
}

/// [`spectrum`], mutable.
#[inline(always)]
#[thermite::no_panic]
fn spectrum_mut<E>(x: &mut [E], e: usize, bins: usize) -> Option<(&mut [E], &mut [E])> {
    x.get_mut(e * 2 * bins..)?.get_mut(..2 * bins)?.split_at_mut_checked(bins)
}

/// `S_ik = beta S_ik + (1 - beta) conj(X_i) X_k` per bin over the newest spectra of all
/// channels. `S` holds every entry, `[re; bins][im; bins]` per entry, row-major.
#[thermite::dispatch(V, outline)]
#[thermite::no_panic]
fn cross_power<V: FloatVector>(fdl: &[V::Element], s: &mut [V::Element], slot: usize, parts: usize, bins: usize, ch: usize, beta: V) {
    let l = V::LANES;
    // Channel `i`'s newest spectrum is entry `i * parts + slot` of `fdl`. The regions
    // hold every entry, so the early returns are unreachable.
    for i in 0..ch {
        let Some((xir, xii)) = spectrum(fdl, i * parts + slot, bins) else {
            return;
        };
        for k in 0..ch {
            let (Some((xkr, xki)), Some((sre, sim))) = (spectrum(fdl, k * parts + slot, bins), spectrum_mut(s, i * ch + k, bins)) else {
                return;
            };
            let rows = xir.chunks_exact(l).zip(xii.chunks_exact(l)).zip(xkr.chunks_exact(l).zip(xki.chunks_exact(l)));
            for (((ar, ai), (br, bi)), (sr, si)) in rows.zip(sre.chunks_exact_mut(l).zip(sim.chunks_exact_mut(l))) {
                let (ar, ai) = (V::from_slice(ar), V::from_slice(ai));
                let (br, bi) = (V::from_slice(br), V::from_slice(bi));
                let re = ar.mul_adde(br, ai * bi);
                let im = ar.mul_sube(bi, ai * br);
                let (s0, s1) = (V::from_slice(sr), V::from_slice(si));
                (s0 - re).mul_adde(beta, re).copy_to_slice(sr);
                (s1 - im).mul_adde(beta, im).copy_to_slice(si);
            }
        }
    }
}

/// `K = mu (c S + delta I)^{-1}` per bin by in-place Gauss-Jordan elimination without
/// pivoting (`c S + delta I` is Hermitian positive semidefinite, so pivots are real, and they
/// are floored at `sqrt(epsilon)` times the trace). `K = 0` in bins where `S` has zero trace.
#[thermite::dispatch(V, outline)]
#[allow(clippy::too_many_arguments)]
#[thermite::no_panic]
fn invert<V: FloatVector>(s: &[V::Element], k: &mut [V::Element], bins: usize, ch: usize, c: V, delta: V, mu: V) {
    let l = V::LANES;
    let lo = super::lms::floor::<V>();
    let eps = V::splat(V::Element::SQRT_EPSILON);
    // The region shapes the caller carves. Checked once here so the bin loop below
    // needs no bounds checks; the early return is unreachable from the caller.
    let g = GramLayout::new(ch, bins);
    let ok = matches!(g, Some(g) if s.len() >= g.total() && k.len() >= g.total()) && bins.is_multiple_of(l);
    debug_assert!(ok, "invert: region shapes do not match");
    let (true, Some(g)) = (ok, g) else {
        return;
    };
    let (sp, kp) = (s.as_ptr(), k.as_mut_ptr());
    for j in (0..bins).step_by(l) {
        // SAFETY: every offset below is `g.at(e, j, l)` for an entry `e` below
        // `g.entries()` (`g.entry(p, q)` with `p, q < ch` is one), and `j + l <= bins`
        // (`bins` is a whole number of vectors), so each load and store ends inside
        // `g.total()` elements (proved in `gram_layout`), which both `s` and `k` hold
        // (checked above).
        unsafe {
            let mut trace = V::ZERO;
            for e in 0..g.entries() {
                let (pr, pi) = g.at(e, j, l);
                let (mut re, im) = (c * V::load_unaligned(sp.add(pr)), c * V::load_unaligned(sp.add(pi)));
                // Diagonal entries. Saturating, so the divisor is visibly nonzero.
                if e % ch.saturating_add(1) == 0 {
                    trace += re;
                    re += delta;
                }
                re.store_unaligned(kp.add(pr));
                im.store_unaligned(kp.add(pi));
            }
            let live = trace.cmp_gt(V::ZERO);
            let floor = ((trace + delta * V::splat(V::Element::from_int(ch as thermite::LargeInt))) * eps).max(lo);
            for p in 0..ch {
                let (dr, di) = g.at(g.entry(p, p), j, l);
                let inv = V::ONE / V::load_unaligned(kp.add(dr)).max(floor);
                V::ONE.store_unaligned(kp.add(dr));
                V::ZERO.store_unaligned(kp.add(di));
                for q in 0..ch {
                    let (qr, qi) = g.at(g.entry(p, q), j, l);
                    (V::load_unaligned(kp.add(qr)) * inv).store_unaligned(kp.add(qr));
                    (V::load_unaligned(kp.add(qi)) * inv).store_unaligned(kp.add(qi));
                }
                for r in 0..ch {
                    if r == p {
                        continue;
                    }
                    let (fr_at, fi_at) = g.at(g.entry(r, p), j, l);
                    let (fr, fi) = (V::load_unaligned(kp.add(fr_at)), V::load_unaligned(kp.add(fi_at)));
                    V::ZERO.store_unaligned(kp.add(fr_at));
                    V::ZERO.store_unaligned(kp.add(fi_at));
                    for q in 0..ch {
                        let (pr, pi) = g.at(g.entry(p, q), j, l);
                        let (ar, ai) = (V::load_unaligned(kp.add(pr)), V::load_unaligned(kp.add(pi)));
                        let (rr, ri) = g.at(g.entry(r, q), j, l);
                        let (br, bi) = (V::load_unaligned(kp.add(rr)), V::load_unaligned(kp.add(ri)));
                        // b -= f a
                        let nr = fr.nmul_adde(ar, fi.mul_adde(ai, br));
                        let ni = fr.nmul_adde(ai, fi.nmul_adde(ar, bi));
                        nr.store_unaligned(kp.add(rr));
                        ni.store_unaligned(kp.add(ri));
                    }
                }
            }
            for e in 0..g.entries() {
                let (pr, pi) = g.at(e, j, l);
                live.select(V::load_unaligned(kp.add(pr)) * mu, V::ZERO).store_unaligned(kp.add(pr));
                live.select(V::load_unaligned(kp.add(pi)) * mu, V::ZERO).store_unaligned(kp.add(pi));
            }
        }
    }
}

/// `v_i = sum_k K_ik u_k` per bin. `u` and `v` hold `ch` spectra.
#[thermite::dispatch(V, outline)]
#[thermite::no_panic]
fn mat_vec<V: FloatVector>(k: &[V::Element], u: &[V::Element], v: &mut [V::Element], bins: usize, ch: usize) {
    let l = V::LANES;
    // Spectra are carved with `get`: the regions hold every entry, so the early returns
    // are unreachable.
    let Some(v) = v.get_mut(..ch * 2 * bins) else {
        return;
    };
    v.fill(V::Element::ZERO);
    let mut i = 0;
    // Two output rows at once: independent accumulator chains per bin chunk.
    while i + 2 <= ch {
        let Some((va, vb)) = v.get_mut(i * 2 * bins..).and_then(|r| r.split_at_mut_checked(2 * bins)) else {
            return;
        };
        let (Some((var, vai)), Some((vbr, vbi))) = (spectrum_mut(va, 0, bins), spectrum_mut(vb, 0, bins)) else {
            return;
        };
        for q in 0..ch {
            let (Some((ur, ui)), Some((kar, kai)), Some((kbr, kbi))) =
                (spectrum(u, q, bins), spectrum(k, i * ch + q, bins), spectrum(k, (i + 1) * ch + q, bins))
            else {
                return;
            };
            let ks = kar.chunks_exact(l).zip(kai.chunks_exact(l)).zip(kbr.chunks_exact(l).zip(kbi.chunks_exact(l)));
            let us = ur.chunks_exact(l).zip(ui.chunks_exact(l));
            let va = var.chunks_exact_mut(l).zip(vai.chunks_exact_mut(l));
            let vb = vbr.chunks_exact_mut(l).zip(vbi.chunks_exact_mut(l));
            for ((((ka, kb), (ur, ui)), (ra, ia)), (rb, ib)) in ks.zip(us).zip(va).zip(vb) {
                let (ur, ui) = (V::from_slice(ur), V::from_slice(ui));
                let (kar, kai) = (V::from_slice(ka.0), V::from_slice(ka.1));
                let (kbr, kbi) = (V::from_slice(kb.0), V::from_slice(kb.1));
                let (rea, ima) = (V::from_slice(ra), V::from_slice(ia));
                let (reb, imb) = (V::from_slice(rb), V::from_slice(ib));
                kar.mul_adde(ur, kai.nmul_adde(ui, rea)).copy_to_slice(ra);
                kar.mul_adde(ui, kai.mul_adde(ur, ima)).copy_to_slice(ia);
                kbr.mul_adde(ur, kbi.nmul_adde(ui, reb)).copy_to_slice(rb);
                kbr.mul_adde(ui, kbi.mul_adde(ur, imb)).copy_to_slice(ib);
            }
        }
        i += 2;
    }
    if i < ch {
        let Some((var, vai)) = spectrum_mut(v, i, bins) else {
            return;
        };
        for q in 0..ch {
            let (Some((ur, ui)), Some((kr, ki))) = (spectrum(u, q, bins), spectrum(k, i * ch + q, bins)) else {
                return;
            };
            let ks = kr.chunks_exact(l).zip(ki.chunks_exact(l));
            let us = ur.chunks_exact(l).zip(ui.chunks_exact(l));
            let vs = var.chunks_exact_mut(l).zip(vai.chunks_exact_mut(l));
            for (((kr, ki), (ur, ui)), (ra, ia)) in ks.zip(us).zip(vs) {
                let (ur, ui) = (V::from_slice(ur), V::from_slice(ui));
                let (kr, ki) = (V::from_slice(kr), V::from_slice(ki));
                let (re, im) = (V::from_slice(ra), V::from_slice(ia));
                kr.mul_adde(ur, ki.nmul_adde(ui, re)).copy_to_slice(ra);
                kr.mul_adde(ui, ki.mul_adde(ur, im)).copy_to_slice(ia);
            }
        }
    }
}
