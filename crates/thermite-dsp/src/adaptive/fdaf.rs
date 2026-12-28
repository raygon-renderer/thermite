//! Partitioned-block frequency-domain adaptive filter (multidelay filter).

use core::marker::PhantomData;

use thermite::math::policy::Policy;
use thermite::prelude::*;

use crate::conv::FftBackend;
use crate::node::BlockSliceNode;

/// How the gradient of an [`Fdaf`] partition is projected back onto a linear (not
/// circular) correlation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Constraint {
    /// Every partition, every block (the constrained FDAF, "fast LMS"): the update is
    /// exactly block LMS, at one inverse and one forward FFT per partition per block.
    Full,
    /// Unconstrained updates, and one partition's weights projected per block, cycling
    /// through them (the alternating constraint of the AUMDF, as Speex's echo canceller and
    /// WebRTC AEC3 constrain): one FFT pair per block whatever the partition
    /// count, and the circular wrap each partition picks up between its turns is
    /// cleared on its turn. Converges nearly as fast as [`Full`](Self::Full).
    Alternating,
    /// Never (the unconstrained FDAF, D. Mansour, A. H. Gray, "Unconstrained
    /// frequency-domain adaptive filter", IEEE Trans. ASSP 30(5), 1982): no FFTs for the
    /// update, but each partition's weights spread over all `2B` circular taps and
    /// converge to a biased (circular) solution when the system is longer than `B`.
    /// With several partitions, which share a tap position at each boundary and couple
    /// through the wrap, convergence is far slower than constrained.
    None,
}

/// The step size of each frequency bin of an [`Fdaf`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Normalization {
    /// A fixed step `mu` on every bin: with [`Constraint::Full`] this is block LMS (time
    /// domain step `mu`, one update per block from the sum of the block's gradients).
    None,
    /// Bin `k` steps by `mu / (P |X_k|^2 / 2 + delta)` with `|X_k|^2` a recursive
    /// average of the input power in the bin (J. J. Shynk, "Frequency-domain and
    /// multirate adaptive filtering", IEEE Signal Processing Magazine 9(1), 1992, eq.
    /// 15). The denominator estimates `M sigma_x^2` (the regressor power of a time-domain
    /// filter of `M = P B` taps) bin by bin, so `mu` has NLMS units (`0 < mu < 2`, `mu`
    /// near 1 fastest) and coloured input converges at nearly one rate across bins.
    PerBin,
}

/// A partitioned-block frequency-domain adaptive filter (PBFDAF, or multidelay filter:
/// J.-S. Soo, K. K. Pang, "Multidelay block frequency domain adaptive filter", IEEE
/// Trans. ASSP 38(2), 1990): an adaptive FIR of `M = P B` taps cut into `P` partitions
/// of `B` taps, held as spectra of FFT size `2B`, frequency bins in lanes.
///
/// A [`BlockSliceNode`] with two inputs per frame (reference `x`, desired `d`) and two
/// outputs (error `e = d - y`, estimate `y`). Every block of `B` frames:
///
/// 1. The last `2B` reference samples are transformed into a frequency-domain delay line
///    of `P` spectra (as in [`Upols`](crate::conv::Upols)).
/// 2. `y` is the last `B` samples of the inverse of `sum_p W_p X_{-p}` (overlap-save),
///    with the weights from before this block.
/// 3. The error, zero-padded in front, is transformed, scaled per bin
///    ([`Normalization`]), and correlated with each partition's input spectrum,
///    `G_p = conj(X_{-p}) E`.
/// 4. Each partition adds `G_p`, projected onto its first `B` taps when the
///    [`Constraint`] says so (inverse FFT, zero the last `B` samples, forward FFT).
///
/// With [`Constraint::Full`] and [`Normalization::None`] this is exactly block LMS on
/// the time-domain filter (Shynk 1992, Table I, generalized to `P` partitions).
///
/// Optionally ([`with_foreground`](Self::with_foreground)) a second, foreground filter
/// produces the outputs while the adaptive one runs in the background (K. Ochiai, T.
/// Araseki, T. Ogihara, "Echo canceler with two echo path models", IEEE Trans.
/// Communications 25(6), 1977, as in Speex's echo canceller): the background is
/// copied to the foreground after [`HOLD`](Self::HOLD) consecutive blocks with a lower
/// error than the foreground's, and reset to the foreground when its smoothed error
/// energy exceeds four times the foreground's (it diverged, typically while a near-end
/// talker is in `d`). The outputs are then the foreground's error and estimate.
///
/// Called with whole blocks it adds no latency of its own. Weights live in the buffer
/// and survive [`reset`](BlockSliceNode::reset). Cost per block: `3 + 2C` FFTs of size
/// `2B` (`C` partitions constrained), plus one more for the foreground, and `O(P B)`
/// elementwise work.
pub struct Fdaf<V: FloatVector, F> {
    fft: F,
    block: usize,
    parts: usize,
    /// Bins per spectrum, `B + 1` rounded up to whole vectors. The padding stays zero.
    bins: usize,
    /// Delay-line slot holding the newest input spectrum.
    slot: usize,
    /// Next partition the alternating constraint projects.
    turn: usize,
    constraint: Constraint,
    normalization: Normalization,
    mu: V::Element,
    beta: V::Element,
    delta: V::Element,
    /// Weight of the recursive power average so far, `1 - beta^k`.
    norm: V::Element,
    foreground: bool,
    /// Smoothed block error energies of the background and foreground filters.
    energy_b: V::Element,
    energy_f: V::Element,
    /// Consecutive blocks the background beat the foreground.
    better: usize,
    _v: PhantomData<V>,
}

/// Buffer regions, in order.
const WINDOW: usize = 0;
const FDL: usize = 1;
const WEIGHTS: usize = 2;
const FORE: usize = 3;
const POWER: usize = 4;
const ACC: usize = 5;
const ERR: usize = 6;
const GRAD: usize = 7;
const TIME: usize = 8;
const REGIONS: usize = 9;

#[inline(always)]
pub(super) fn regions<E, const N: usize>(buf: &mut [E], lens: [usize; N]) -> [&mut [E]; N] {
    let mut rest = buf;
    core::array::from_fn(|i| {
        let (head, tail) = core::mem::take(&mut rest).split_at_mut(lens[i]);
        rest = tail;
        head
    })
}

impl<V: FloatVector, F: FftBackend<V::Element>> Fdaf<V, F> {
    /// Consecutive better blocks before the background is copied to the foreground.
    pub const HOLD: usize = 5;

    /// A filter of `len` taps (rounded up to whole partitions of `block`), all zero, with
    /// the given constraint and normalization and step `mu`. `fft` must have length
    /// `2 * block`. The power average's time constant defaults to `max(2P, 4)` blocks and
    /// the regularization `delta` to `M` times the element's machine epsilon (negligible
    /// for unit-scale signals, see [`set_regularization`](Self::set_regularization)).
    ///
    /// # Panics
    ///
    /// If `block` or `len` is zero or `fft.len() != 2 * block`.
    // RULE ZERO: construction only; names `V` for its lane count, scalar element math.
    pub fn new(fft: F, block: usize, len: usize, constraint: Constraint, normalization: Normalization, mu: V::Element) -> Self {
        assert!(block > 0 && len > 0, "block and len must be nonzero");
        assert_eq!(fft.len(), 2 * block, "FFT length must be twice the block");
        let parts = len.div_ceil(block);
        let bins = (block + 1).div_ceil(V::LANES) * V::LANES;
        let int = |n: usize| V::Element::from_int(n as thermite::LargeInt);
        Self {
            fft,
            block,
            parts,
            bins,
            slot: 0,
            turn: 0,
            constraint,
            normalization,
            mu,
            beta: V::Element::ONE - V::Element::ONE / int((2 * parts).max(4)),
            delta: V::Element::EPSILON * int(parts * block),
            norm: V::Element::ZERO,
            foreground: false,
            energy_b: V::Element::ZERO,
            energy_f: V::Element::ZERO,
            better: 0,
            _v: PhantomData,
        }
    }

    /// Adds the foreground filter (see the type docs). Call before sizing the buffer.
    #[inline(always)]
    pub fn with_foreground(mut self) -> Self {
        self.foreground = true;
        self
    }

    /// Partitions `P`.
    #[inline(always)]
    pub fn parts(&self) -> usize {
        self.parts
    }

    /// Taps `M = P B`.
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

    /// Sets the forgetting factor `beta` of the per-bin power average
    /// `p = beta p + (1 - beta) |X|^2` (`0 <= beta < 1`).
    ///
    /// # Panics
    ///
    /// If `beta` is outside `[0, 1)`.
    #[inline(always)]
    pub fn set_power_smoothing(&mut self, beta: V::Element) {
        assert!(beta >= V::Element::ZERO && beta < V::Element::ONE, "beta must be in [0, 1)");
        self.beta = beta;
    }

    /// Sets the regularization `delta` added to every bin's power (units of `M
    /// sigma_x^2`), a noise gate on weakly excited bins.
    #[inline(always)]
    pub fn set_regularization(&mut self, delta: V::Element) {
        self.delta = delta;
    }

    #[inline(always)]
    fn lens(&self) -> [usize; REGIONS] {
        let line = self.parts * 2 * self.bins;
        let mut lens = [0; REGIONS];
        lens[WINDOW] = 2 * self.block;
        lens[FDL] = line;
        lens[WEIGHTS] = line;
        lens[FORE] = if self.foreground { line } else { 0 };
        lens[POWER] = self.bins;
        lens[ACC] = 2 * self.bins;
        lens[ERR] = 2 * self.bins;
        lens[GRAD] = 2 * self.bins;
        lens[TIME] = 2 * self.block;
        lens
    }

    /// Loads time-domain taps (at most `len()`) into the adaptive filter (and the
    /// foreground, if any), the rest zero.
    ///
    /// # Panics
    ///
    /// If `taps` is too long.
    // RULE ZERO: element copies and FFT backend calls; no `V` arithmetic.
    pub fn set_weights(&mut self, buf: &mut [V::Element], taps: &[V::Element]) {
        let (b, bins) = (self.block, self.bins);
        assert!(taps.len() <= self.len(), "more taps than the filter holds");
        let r = regions(buf, self.lens());
        let [_, _, w, fore, _, _, _, _, time] = r;
        for p in 0..self.parts {
            time.fill(V::Element::ZERO);
            let t = &taps[(p * b).min(taps.len())..((p + 1) * b).min(taps.len())];
            time[..t.len()].copy_from_slice(t);
            let spec = &mut w[p * 2 * bins..][..2 * bins];
            let (re, im) = spec.split_at_mut(bins);
            self.fft.forward(time, re, im);
        }
        if self.foreground {
            fore.copy_from_slice(w);
        }
    }

    /// The adaptive (background) filter's time-domain taps into `out` (`len()`
    /// elements): the first `B` samples of each partition's inverse transform. Under
    /// [`Constraint::Full`] these are the whole filter. Otherwise each partition also
    /// holds circular-wrap taps in its last `B` samples, not reported.
    ///
    /// # Panics
    ///
    /// If `out.len() != len()`.
    // RULE ZERO: forwards to `read_weights`; no `V` arithmetic.
    pub fn weights(&mut self, buf: &mut [V::Element], out: &mut [V::Element]) {
        self.read_weights(buf, out, false);
    }

    /// [`weights`](Self::weights) of the foreground filter.
    ///
    /// # Panics
    ///
    /// If there is no foreground filter or `out.len() != len()`.
    // RULE ZERO: forwards to `read_weights`; no `V` arithmetic.
    pub fn foreground_weights(&mut self, buf: &mut [V::Element], out: &mut [V::Element]) {
        assert!(self.foreground, "no foreground filter");
        self.read_weights(buf, out, true);
    }

    // RULE ZERO: inverse FFTs and a scalar element scale; no `V` arithmetic.
    fn read_weights(&mut self, buf: &mut [V::Element], out: &mut [V::Element], fg: bool) {
        let (b, bins) = (self.block, self.bins);
        assert_eq!(out.len(), self.len(), "out must hold len() taps");
        let [_, _, w, fore, _, _, _, _, time] = regions(buf, self.lens());
        let w = if fg { fore } else { w };
        let inv = V::Element::ONE / V::Element::from_int((2 * b) as thermite::LargeInt);
        for p in 0..self.parts {
            let (re, im) = w[p * 2 * bins..][..2 * bins].split_at(bins);
            self.fft.inverse(re, im, time);
            for (o, t) in out[p * b..][..b].iter_mut().zip(&time[..b]) {
                *o = *t * inv;
            }
        }
    }
}

#[cfg(feature = "realfft")]
impl<V: FloatVector> Fdaf<V, crate::conv::RealFft<V::Element>>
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
    pub fn with_real_fft(block: usize, len: usize, constraint: Constraint, normalization: Normalization, mu: V::Element) -> Self {
        Self::new(crate::conv::RealFft::new(2 * block), block, len, constraint, normalization, mu)
    }
}

impl<V: FloatVector, F: FftBackend<V::Element>> BlockSliceNode<V> for Fdaf<V, F> {
    #[inline(always)]
    fn inputs(&self) -> usize {
        2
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
    // ...), the rest is FFT backend calls and scalar element loops over one block.
    fn process_p<P: Policy>(&mut self, buf: &mut [V::Element], input: &[V::Element], output: &mut [V::Element]) {
        let (b, bins, parts) = (self.block, self.bins, self.parts);
        assert_eq!(input.len(), 2 * b, "input must be one block of (x, d) frames");
        assert_eq!(output.len(), 2 * b, "output must be one block of (e, y) frames");
        let lens = self.lens();
        let [window, fdl, w, fore, power, acc, err, grad, time] = regions(buf, lens);
        let inv_n = V::Element::ONE / V::Element::from_int((2 * b) as thermite::LargeInt);

        window.copy_within(b.., 0);
        for t in 0..b {
            window[b + t] = input[2 * t];
        }
        let slot = self.slot;
        {
            let (xr, xi) = fdl[slot * 2 * bins..][..2 * bins].split_at_mut(bins);
            self.fft.forward(window, xr, xi);
        }

        // Background estimate and error. The error goes to `time[b..]`.
        mac::<V>(fdl, w, acc, slot, parts, bins, 1);
        {
            let (re, im) = acc.split_at(bins);
            self.fft.inverse(re, im, time);
        }
        let mut eb = V::Element::ZERO;
        for t in 0..b {
            let y = time[b + t] * inv_n;
            let e = input[2 * t + 1] - y;
            time[b + t] = e;
            output[2 * t] = e;
            output[2 * t + 1] = y;
            eb = eb + e * e;
        }

        if self.foreground {
            mac::<V>(fdl, fore, acc, slot, parts, bins, 1);
            let ef = {
                let (re, im) = acc.split_at(bins);
                self.fft.inverse(re, im, grad_time(grad, b));
                let yt = &grad_time(grad, b)[b..];
                let mut ef = V::Element::ZERO;
                for t in 0..b {
                    let y = yt[t] * inv_n;
                    let e = input[2 * t + 1] - y;
                    output[2 * t] = e;
                    output[2 * t + 1] = y;
                    ef = ef + e * e;
                }
                ef
            };
            if self.two_filter(w, fore, eb, ef) {
                // The restored weights step on their own error, not the discarded ones'.
                for t in 0..b {
                    time[b + t] = output[2 * t];
                }
            }
        }

        if self.mu != V::Element::ZERO {
            time[..b].fill(V::Element::ZERO);
            {
                let (re, im) = err.split_at_mut(bins);
                self.fft.forward(time, re, im);
            }
            let mu = V::splat(self.mu);
            match self.normalization {
                Normalization::None => scale::<V>(err, mu),
                Normalization::PerBin => {
                    let beta = self.beta;
                    self.norm = beta * self.norm + (V::Element::ONE - beta);
                    let half_p = V::Element::from_int(parts as thermite::LargeInt) * V::Element::FRAC_1_2;
                    normalize::<V>(
                        &fdl[slot * 2 * bins..][..2 * bins],
                        power,
                        err,
                        bins,
                        V::splat(beta),
                        mu,
                        V::splat(half_p / self.norm),
                        V::splat(self.delta),
                    );
                }
            }
            let mut s = slot;
            for p in 0..parts {
                let x = &fdl[s * 2 * bins..][..2 * bins];
                let wp = &mut w[p * 2 * bins..][..2 * bins];
                match self.constraint {
                    Constraint::Full => {
                        conj_mul::<V>(x, err, grad, bins);
                        project(&mut self.fft, grad, time, bins, b);
                        add::<V>(wp, grad);
                    }
                    // Projecting the weights (not this block's gradient) also clears the
                    // wrap the unconstrained updates left since the partition's last turn.
                    Constraint::Alternating => {
                        conj_mac::<V>(x, err, wp, bins);
                        if p == self.turn {
                            project(&mut self.fft, wp, time, bins, b);
                        }
                    }
                    Constraint::None => conj_mac::<V>(x, err, wp, bins),
                }
                s = if s == 0 { parts - 1 } else { s - 1 };
            }
            self.turn = if self.turn + 1 == parts { 0 } else { self.turn + 1 };
        }
        self.slot = if slot + 1 == parts { 0 } else { slot + 1 };
    }

    // RULE ZERO: element fills only; no `V` arithmetic.
    fn reset(&mut self, buf: &mut [V::Element]) {
        let [window, fdl, _, _, power, acc, err, grad, time] = regions(buf, self.lens());
        for r in [window, fdl, power, acc, err, grad, time] {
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

/// The `2B` time samples a foreground inverse may use: the gradient region, idle until
/// the update (it holds `2 bins >= 2B` elements).
#[inline(always)]
#[thermite::no_panic]
fn grad_time<E>(grad: &mut [E], b: usize) -> &mut [E] {
    let n = (2 * b).min(grad.len());
    &mut grad[..n]
}

impl<V: FloatVector, F: FftBackend<V::Element>> Fdaf<V, F> {
    /// The foreground / background decision for one block with error energies `eb`
    /// (background) and `ef` (foreground). `true` if it reset the background.
    // RULE ZERO: forwards to the scalar `two_filter`; no `V` arithmetic.
    fn two_filter(&mut self, w: &mut [V::Element], fore: &mut [V::Element], eb: V::Element, ef: V::Element) -> bool {
        two_filter(&mut self.energy_b, &mut self.energy_f, &mut self.better, Self::HOLD, w, fore, eb, ef)
    }
}

/// The foreground / background decision shared by the FDAFs: smoothed energies
/// `energy_b`, `energy_f`, the count of consecutive better blocks, and this block's
/// error energies `eb`, `ef`. `true` if it reset the background `w` to the foreground: the
/// caller then adapts on the foreground's error.
#[allow(clippy::too_many_arguments)]
#[thermite::no_panic]
pub(super) fn two_filter<E: FloatElement>(
    energy_b: &mut E,
    energy_f: &mut E,
    better: &mut usize,
    hold: usize,
    w: &mut [E],
    fore: &mut [E],
    eb: E,
    ef: E,
) -> bool {
    let half = E::FRAC_1_2;
    *energy_b = half * *energy_b + eb;
    *energy_f = half * *energy_f + ef;
    if eb < ef && *energy_b < *energy_f {
        *better += 1;
        if *better >= hold {
            // `w` and `fore` are same-sized weight regions.
            for (f, &x) in fore.iter_mut().zip(w.iter()) {
                *f = x;
            }
            *energy_f = *energy_b;
            *better = 0;
        }
    } else {
        *better = 0;
        let four = E::from_int(4);
        if *energy_b > four * *energy_f {
            for (x, &f) in w.iter_mut().zip(fore.iter()) {
                *x = f;
            }
            *energy_b = *energy_f;
            return true;
        }
    }
    false
}

/// Projects `spec` (`[re; bins][im; bins]`, size `2b` transform) onto signals that are
/// zero in their last `b` samples, through the `2b` scratch `time`.
pub(super) fn project<E: FloatElement, F: FftBackend<E>>(fft: &mut F, spec: &mut [E], time: &mut [E], bins: usize, b: usize) {
    {
        let (re, im) = spec.split_at(bins);
        fft.inverse(re, im, time);
    }
    let inv_n = E::ONE / E::from_int((2 * b) as thermite::LargeInt);
    for v in &mut time[..b] {
        *v = *v * inv_n;
    }
    time[b..].fill(E::ZERO);
    let (re, im) = spec.split_at_mut(bins);
    fft.forward(time, re, im);
}

/// `x *= s` over whole vectors.
#[thermite::dispatch(V, outline)]
#[thermite::no_panic]
pub(super) fn scale<V: FloatVector>(x: &mut [V::Element], s: V) {
    for chunk in x.chunks_exact_mut(V::LANES) {
        (V::from_slice(chunk) * s).copy_to_slice(chunk);
    }
}

/// `w += g` over whole vectors.
#[thermite::dispatch(V, outline)]
#[thermite::no_panic]
pub(super) fn add<V: FloatVector>(w: &mut [V::Element], g: &[V::Element]) {
    // `w` and `g` are both one partition's spectrum.
    for (chunk, gc) in w.chunks_exact_mut(V::LANES).zip(g.chunks_exact(V::LANES)) {
        (V::from_slice(chunk) + V::from_slice(gc)).copy_to_slice(chunk);
    }
}

/// `out = conj(x) e` per bin. Spectra are `[re; bins][im; bins]`.
#[thermite::dispatch(V, outline)]
#[thermite::no_panic]
pub(super) fn conj_mul<V: FloatVector>(x: &[V::Element], e: &[V::Element], out: &mut [V::Element], bins: usize) {
    let l = V::LANES;
    // Every spectrum holds `2 bins` elements and `bins` is a whole number of vectors.
    let (Some((xr, xi)), Some((er, ei)), Some((or, oi))) =
        (x.split_at_checked(bins), e.split_at_checked(bins), out.split_at_mut_checked(bins))
    else {
        return;
    };
    let rows = xr.chunks_exact(l).zip(xi.chunks_exact(l)).zip(er.chunks_exact(l).zip(ei.chunks_exact(l)));
    for (((xr, xi), (er, ei)), (or, oi)) in rows.zip(or.chunks_exact_mut(l).zip(oi.chunks_exact_mut(l))) {
        let (xr, xi, er, ei) = (V::from_slice(xr), V::from_slice(xi), V::from_slice(er), V::from_slice(ei));
        xr.mul_adde(er, xi * ei).copy_to_slice(or);
        xr.mul_sube(ei, xi * er).copy_to_slice(oi);
    }
}

/// `w += conj(x) e` per bin.
#[thermite::dispatch(V, outline)]
#[thermite::no_panic]
fn conj_mac<V: FloatVector>(x: &[V::Element], e: &[V::Element], w: &mut [V::Element], bins: usize) {
    let l = V::LANES;
    // Every spectrum holds `2 bins` elements and `bins` is a whole number of vectors.
    let (Some((xr, xi)), Some((er, ei)), Some((wr, wi))) =
        (x.split_at_checked(bins), e.split_at_checked(bins), w.split_at_mut_checked(bins))
    else {
        return;
    };
    let rows = xr.chunks_exact(l).zip(xi.chunks_exact(l)).zip(er.chunks_exact(l).zip(ei.chunks_exact(l)));
    for (((xr, xi), (er, ei)), (wr, wi)) in rows.zip(wr.chunks_exact_mut(l).zip(wi.chunks_exact_mut(l))) {
        let (xr, xi, er, ei) = (V::from_slice(xr), V::from_slice(xi), V::from_slice(er), V::from_slice(ei));
        let re = xr.mul_adde(er, xi.mul_adde(ei, V::from_slice(wr)));
        let im = xr.mul_adde(ei, xi.nmul_adde(er, V::from_slice(wi)));
        re.copy_to_slice(wr);
        im.copy_to_slice(wi);
    }
}

/// Updates the bin powers from the newest input spectrum `x` and scales the error
/// spectrum by `mu / max(c p + delta, MIN_POSITIVE / EPSILON)`, or by zero in bins that
/// have never seen power (so silent input never forms `0 * inf`).
#[thermite::dispatch(V, outline)]
#[allow(clippy::too_many_arguments)]
#[thermite::no_panic]
pub(super) fn normalize<V: FloatVector>(
    x: &[V::Element],
    power: &mut [V::Element],
    err: &mut [V::Element],
    bins: usize,
    beta: V,
    mu: V,
    c: V,
    delta: V,
) {
    let l = V::LANES;
    // Spectra hold `2 bins` elements, `power` `bins`, and `bins` is a whole number of vectors.
    let (Some((xr, xi)), Some((er, ei)), Some(power)) =
        (x.split_at_checked(bins), err.split_at_mut_checked(bins), power.get_mut(..bins))
    else {
        return;
    };
    let rows = xr.chunks_exact(l).zip(xi.chunks_exact(l)).zip(power.chunks_exact_mut(l));
    for (((xr, xi), pw), (er, ei)) in rows.zip(er.chunks_exact_mut(l).zip(ei.chunks_exact_mut(l))) {
        let (xr, xi) = (V::from_slice(xr), V::from_slice(xi));
        let mag = xr.mul_adde(xr, xi * xi);
        let p = V::from_slice(pw);
        let p = (p - mag).mul_adde(beta, mag);
        p.copy_to_slice(pw);
        let g = p
            .cmp_gt(V::ZERO)
            .select(mu / p.mul_adde(c, delta).max(super::lms::floor::<V>()), V::ZERO);
        (V::from_slice(er) * g).copy_to_slice(er);
        (V::from_slice(ei) * g).copy_to_slice(ei);
    }
}

/// `acc = sum_c sum_p X_c[slot - p] W_{c,p}` over every bin. Channel `c`'s delay line
/// and weights start `c * parts * 2 * bins` into `fdl` and `w`.
#[thermite::dispatch(V, outline)]
#[allow(clippy::too_many_arguments)]
#[thermite::no_panic]
pub(super) fn mac<V: FloatVector>(
    fdl: &[V::Element],
    w: &[V::Element],
    acc: &mut [V::Element],
    slot: usize,
    parts: usize,
    bins: usize,
    channels: usize,
) {
    let l = V::LANES;
    // The region shapes the callers carve. Checked once here so the bin loop below
    // needs no bounds checks; the early return is unreachable from the callers.
    let spec = bins.checked_mul(2);
    let line = spec.and_then(|n| n.checked_mul(parts));
    let total = line.and_then(|n| n.checked_mul(channels));
    let (Some(spec), Some(line), Some(total)) = (spec, line, total) else {
        return;
    };
    let ok = bins.is_multiple_of(l) && slot < parts && fdl.len() >= total && w.len() >= total && acc.len() >= spec;
    debug_assert!(ok, "mac: region shapes do not match");
    if !ok {
        return;
    }
    let (fp, wp, ap) = (fdl.as_ptr(), w.as_ptr(), acc.as_mut_ptr());
    for j in (0..bins).step_by(l) {
        let (mut rr, mut ii, mut ri, mut ir) = (V::ZERO, V::ZERO, V::ZERO, V::ZERO);
        for c in 0..channels {
            let mut s = slot;
            for p in 0..parts {
                let (x, h) = (c * line + s * spec + j, c * line + p * spec + j);
                // SAFETY: `c < channels`, `s, p < parts` and `j + l <= bins` (`bins` is a
                // whole number of vectors), so both spectra's loads end by `c * line +
                // (s or p) * spec + spec <= total`, checked above.
                let (xr, xi, hr, hi) = unsafe {
                    (
                        V::load_unaligned(fp.add(x)),
                        V::load_unaligned(fp.add(x + bins)),
                        V::load_unaligned(wp.add(h)),
                        V::load_unaligned(wp.add(h + bins)),
                    )
                };
                rr = xr.mul_adde(hr, rr);
                ii = xi.mul_adde(hi, ii);
                ri = xr.mul_adde(hi, ri);
                ir = xi.mul_adde(hr, ir);
                s = if s == 0 { parts - 1 } else { s - 1 };
            }
        }
        // SAFETY: `j + l <= bins` and `acc` holds `spec = 2 bins`, checked above.
        unsafe {
            (rr - ii).store_unaligned(ap.add(j));
            (ri + ir).store_unaligned(ap.add(bins + j));
        }
    }
}
