//! Streaming polyphase FIR decimation and interpolation by integer factors, lanes =
//! channels: every lane is its own signal and all lanes share the taps.
//!
//! A decimator by `M` computes only the outputs it keeps, `$y_k = \sum_j h_j x_{kM - j}$`,
//! so each costs `K` multiply-adds for `K` taps (`K / M` per input). An interpolator by
//! `L` splits the taps into `L` branches `$h_{p + jL}$` and produces `L` outputs per input,
//! `$y_{nL + p} = \sum_j h_{p + jL} x_{n - j}$` (the zeros of the stuffed signal are never
//! multiplied): `K / L` multiply-adds per output. Both keep their history in a doubled
//! ring (each input written twice, one ring length apart), so the latest samples are
//! always one contiguous run and every dot product runs in four independent chains.

use alloc::vec;
use alloc::vec::Vec;

use thermite::prelude::*;

/// Decimation by an integer factor with an FIR, lanes = channels.
///
/// Outputs are `$y_k = \sum_j h_j x_{kM - j}$`, counting inputs from 0 since the last
/// [`reset`](Self::reset): the first input produces the first output, then every
/// `M`-th. This is `upfirdn(h, x, 1, M)` cut into blocks of any length.
#[derive(Debug, Clone)]
pub struct FirDecimator<V> {
    /// Taps reversed, oldest input first.
    taps: Vec<V>,
    factor: usize,
    hist: Vec<V>,
    pos: usize,
    /// Inputs until the next output.
    wait: usize,
}

#[thermite::no_panic_all]
impl<V: FloatVector> FirDecimator<V> {
    /// A decimator by `factor` with taps `h`, at rest.
    ///
    /// # Panics
    ///
    /// If `h` is empty or `factor` is zero.
    // RULE ZERO: construction only. Splats the taps into a Vec once.
    #[may_panic]
    pub fn new(h: &[V::Element], factor: usize) -> Self {
        assert!(!h.is_empty() && factor > 0, "need taps and a nonzero factor");
        let k = h.len();
        Self {
            taps: h.iter().rev().map(|&t| V::splat(t)).collect(),
            factor,
            hist: vec![V::ZERO; 2 * k],
            pos: 0,
            wait: 0,
        }
    }

    /// The decimation factor.
    #[inline(always)]
    pub fn factor(&self) -> usize {
        self.factor
    }

    /// How many outputs the next `inputs` inputs produce.
    #[inline(always)]
    pub fn outputs_for(&self, inputs: usize) -> usize {
        // `new` rejects a zero factor.
        if inputs > self.wait { (inputs - self.wait - 1) / self.factor.max(1) + 1 } else { 0 }
    }

    /// Feeds `x` and writes the outputs it completes to the front of `y`, returning
    /// how many.
    ///
    /// # Panics
    ///
    /// If `y` is shorter than [`outputs_for`](Self::outputs_for)`(x.len())`.
    #[inline(always)]
    #[may_panic]
    pub fn process(&mut self, x: &[V], y: &mut [V]) -> usize {
        self.process_p::<crate::policy::DefaultDspPolicy>(x, y)
    }

    /// [`process`](Self::process) under policy `P`: at `Best` and `Reference` precision
    /// each output is a compensated dot product (Ogita, Rump and Oishi, "Accurate sum and
    /// dot product", SIAM J. Sci. Comput. 26(6), 2005), rounded once.
    ///
    /// # Panics
    ///
    /// As [`process`](Self::process).
    #[inline(always)]
    #[may_panic]
    pub fn process_p<P: thermite::math::policy::Policy>(&mut self, x: &[V], y: &mut [V]) -> usize {
        assert!(y.len() >= self.outputs_for(x.len()), "output too short");
        decimate_block::<V, P>(self, x, y)
    }

    /// Clears the history, so the next input produces an output.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.hist.fill(V::ZERO);
        (self.pos, self.wait) = (0, 0);
    }
}

#[thermite::dispatch(V, outline)]
#[thermite::no_panic]
fn decimate_block<V: FloatVector, P: thermite::math::policy::Policy>(d: &mut FirDecimator<V>, x: &[V], y: &mut [V]) -> usize {
    let k = d.taps.len();
    let mut out = 0;
    // `hist` holds `2k` with `pos < k`, and `process_p` checked `y`.
    for &v in x {
        if let Some(s) = d.hist.get_mut(d.pos) {
            *s = v;
        }
        if let Some(s) = d.hist.get_mut(d.pos + k) {
            *s = v;
        }
        d.pos = if d.pos + 1 == k { 0 } else { d.pos + 1 };
        if d.wait == 0 {
            // The latest k inputs, oldest first, are hist[pos .. pos + k].
            let w = d.hist.get(d.pos..d.pos + k).unwrap_or_default();
            let r = if const { crate::policy::accurate::<P>() } { crate::policy::dot2(&d.taps, w) } else { dot(&d.taps, w) };
            if let Some(o) = y.get_mut(out) {
                *o = r;
            }
            out += 1;
            d.wait = d.factor;
        }
        d.wait -= 1;
    }
    out
}

/// Interpolation by an integer factor with an FIR, lanes = channels.
///
/// Each input `$x_n$` produces the `L` outputs `$y_{nL + p} = \sum_j h_{p + jL} x_{n - j}$`,
/// `upfirdn(h, x, L, 1)` cut into blocks. The passband gain is that of `h` over `L`:
/// scale the taps by `L` for unit gain.
#[derive(Debug, Clone)]
pub struct FirInterpolator<V> {
    /// `factor` branches of `len` taps each, each reversed (oldest input first).
    branches: Vec<V>,
    factor: usize,
    len: usize,
    hist: Vec<V>,
    pos: usize,
}

#[thermite::no_panic_all]
impl<V: FloatVector> FirInterpolator<V> {
    /// An interpolator by `factor` with taps `h` (zero-padded to a multiple of
    /// `factor`), at rest.
    ///
    /// # Panics
    ///
    /// If `h` is empty or `factor` is zero.
    // RULE ZERO: construction only. Splats the taps into a Vec once.
    #[may_panic]
    pub fn new(h: &[V::Element], factor: usize) -> Self {
        assert!(!h.is_empty() && factor > 0, "need taps and a nonzero factor");
        let len =h.len().div_ceil(factor);
        let mut branches = vec![V::ZERO; factor * len];
        for p in 0..factor {
            for j in 0..len {
                if let Some(&t) = h.get(p + j * factor) {
                    branches[p * len + (len - 1 - j)] = V::splat(t);
                }
            }
        }
        Self {
            branches,
            factor,
            len,
            hist: vec![V::ZERO; 2 * len],
            pos: 0,
        }
    }

    /// The interpolation factor.
    #[inline(always)]
    pub fn factor(&self) -> usize {
        self.factor
    }

    /// Feeds `x` and writes its `x.len() * factor` outputs to the front of `y`.
    ///
    /// # Panics
    ///
    /// If `y` is shorter than `x.len() * factor`.
    #[inline(always)]
    #[may_panic]
    pub fn process(&mut self, x: &[V], y: &mut [V]) {
        self.process_p::<crate::policy::DefaultDspPolicy>(x, y);
    }

    /// [`process`](Self::process) under policy `P`: compensated dot products at `Best`
    /// and `Reference` precision, as [`FirDecimator::process_p`].
    ///
    /// # Panics
    ///
    /// As [`process`](Self::process).
    #[inline(always)]
    #[may_panic]
    pub fn process_p<P: thermite::math::policy::Policy>(&mut self, x: &[V], y: &mut [V]) {
        assert!(super::holds_product(y.len(), x.len(), self.factor), "output too short");
        interpolate_block::<V, P>(self, x, y);
    }

    /// Clears the history.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.hist.fill(V::ZERO);
        self.pos = 0;
    }
}

#[thermite::dispatch(V, outline)]
#[thermite::no_panic]
fn interpolate_block<V: FloatVector, P: thermite::math::policy::Policy>(d: &mut FirInterpolator<V>, x: &[V], y: &mut [V]) {
    let len = d.len;
    // `hist` holds `2 len` with `pos < len`, `branches` `factor` rows of `len` (both > 0),
    // and `process_p` checked `y` holds `x.len() * factor`.
    for (&v, out) in x.iter().zip(y.chunks_mut(d.factor.max(1))) {
        if let Some(s) = d.hist.get_mut(d.pos) {
            *s = v;
        }
        if let Some(s) = d.hist.get_mut(d.pos + len) {
            *s = v;
        }
        d.pos = if d.pos + 1 == len { 0 } else { d.pos + 1 };
        let window = d.hist.get(d.pos..d.pos + len).unwrap_or_default();
        for (o, br) in out.iter_mut().zip(d.branches.chunks_exact(len.max(1))) {
            *o = if const { crate::policy::accurate::<P>() } { crate::policy::dot2(br, window) } else { dot(br, window) };
        }
    }
}

/// `sum_i a[i] b[i]` in four chains.
#[inline(always)]
#[thermite::no_panic]
fn dot<V: FloatVector>(a: &[V], b: &[V]) -> V {
    let ((ca, ra), (cb, rb)) = (a.as_chunks::<4>(), b.as_chunks::<4>());
    let mut acc = [V::ZERO; 4];
    for (a, b) in ca.iter().zip(cb) {
        acc[0] = a[0].mul_adde(b[0], acc[0]);
        acc[1] = a[1].mul_adde(b[1], acc[1]);
        acc[2] = a[2].mul_adde(b[2], acc[2]);
        acc[3] = a[3].mul_adde(b[3], acc[3]);
    }
    for (a, b) in ra.iter().zip(rb) {
        acc[0] = a.mul_adde(*b, acc[0]);
    }
    (acc[0] + acc[1]) + (acc[2] + acc[3])
}

/// One stream decimated by `factor` with the FIR `h`, lanes = consecutive outputs:
/// `upfirdn(h, x, 1, factor)` (the full convolution, every `factor`-th sample) in
/// polyphase form. The input is split once into `factor` phase streams
/// `$x^{(p)}_j = x_{jM - p}$`. Each output vector is then `$\sum_p \sum_q h_{qM+p}
/// x^{(p)}_{i - q}$` with the tap broadcast and the phase stream loaded unaligned, `K /
/// \text{LANES}` multiply-adds per output for `K` taps.
///
/// # Panics
///
/// If `h` or `x` is empty or `factor` is zero.
// RULE ZERO: scalar phase staging. The filtering is the dispatched
// `decimate_stream_kernel`.
pub fn decimate_stream<V: FloatVector>(h: &[V::Element], factor: usize, x: &[V::Element]) -> Vec<V::Element> {
    assert!(!h.is_empty() && !x.is_empty() && factor > 0, "need taps, a signal and a factor");
    let m = factor;
    let out_len = ((x.len() - 1) + h.len() - 1) / m + 1;
    let branch = h.len().div_ceil(m);
    let l = V::LANES;
    let blocks = out_len.div_ceil(l);
    // Phase streams, front-padded by `branch - 1` zeros (for i - q < 0) and long enough
    // for whole output vectors.
    let pad = branch - 1;
    let plen = pad + blocks * l;
    let zero = <V::Element as FloatElement>::from_int(0);
    let mut phases = Vec::new();
    split_phases(&[], x, 0, m, pad, plen, zero, &mut phases);
    let taps = phase_taps(h, m, zero);
    let mut y = vec![zero; blocks * l];
    decimate_stream_kernel::<V>(&phases, plen, pad, &taps, branch, m, &mut y);
    y.truncate(out_len);
    y
}

/// The taps `h` regrouped phase-major for [`decimate_stream_kernel`]: phase `p` holds
/// `$h_{qM + p}$` at `p branch + q`, zero past the end.
pub(super) fn phase_taps<E: Copy>(h: &[E], m: usize, zero: E) -> Vec<E> {
    let branch = h.len().div_ceil(m);
    let mut taps = vec![zero; m * branch];
    for (k, &t) in h.iter().enumerate() {
        taps[(k % m) * branch + k / m] = t;
    }
    taps
}

/// Splits `ext` into the `m` phase streams of a decimation whose output `i` sits at
/// `ext[e0 + i m]`: stream `p`, `plen` long, holds `ext[e0 + j m - p]` at `pad + j`, zero
/// where that index falls outside `ext`.
///
/// `ext` is given in two parts, `head` then `tail` (a carried history and a new block),
/// so the caller never concatenates them.
#[allow(clippy::too_many_arguments)]
pub(super) fn split_phases<E: Copy>(
    head: &[E],
    tail: &[E],
    e0: usize,
    m: usize,
    pad: usize,
    plen: usize,
    zero: E,
    phases: &mut Vec<E>,
) {
    phases.clear();
    phases.resize(m * plen, zero);
    let (nh, n) = (head.len(), head.len() + tail.len());
    for (p, stream) in phases.chunks_exact_mut(plen).enumerate() {
        for (jj, s) in stream.iter_mut().enumerate() {
            let idx = e0 as isize + (jj as isize - pad as isize) * m as isize - p as isize;
            if idx >= 0 && (idx as usize) < n {
                let i = idx as usize;
                *s = if i < nh { head[i] } else { tail[i - nh] };
            }
        }
    }
}

/// Keeps the last `hist.len()` samples of `hist` followed by `x` in `hist`.
#[thermite::no_panic]
pub(super) fn carry_tail<E: Copy>(hist: &mut [E], x: &[E]) {
    let k = hist.len();
    if x.len() >= k {
        hist.copy_from_slice(&x[x.len() - k..]);
    } else {
        hist.copy_within(x.len().., 0);
        hist[k - x.len()..].copy_from_slice(x);
    }
}

/// Fills `y` (whole vectors): output `i` is the sum over phases `p` and taps `q` of
/// `taps[p * branch + q] * phases[p * plen + pad + i - q]`.
#[thermite::dispatch(V, outline)]
pub(super) fn decimate_stream_kernel<V: FloatVector>(
    phases: &[V::Element],
    plen: usize,
    pad: usize,
    taps: &[V::Element],
    branch: usize,
    m: usize,
    y: &mut [V::Element],
) {
    let l = V::LANES;
    // Checked, so the kernel is sound on its own: a wrapped size would pass short slices
    // to the unchecked loads.
    assert!(
        pad >= branch.saturating_sub(1)
            && matches!(pad.checked_add(y.len()), Some(e) if e <= plen)
            && matches!(m.checked_mul(plen), Some(e) if phases.len() >= e)
            && matches!(m.checked_mul(branch), Some(e) if taps.len() >= e),
        "phase layout too short"
    );
    for (b, out) in y.chunks_exact_mut(l).enumerate() {
        let i = b * l;
        let mut acc = [V::ZERO; 4];
        for p in 0..m {
            let stream = &phases[p * plen..(p + 1) * plen];
            let h = &taps[p * branch..(p + 1) * branch];
            // x^(p)_{i - q .. i - q + L} sits at pad + i - q, four taps per step in
            // independent chains.
            // SAFETY: q < branch <= pad + 1, so pad + i - q >= 0, and pad + i - q + l <=
            // pad + y.len() <= plen = stream.len() (asserted above).
            let at = |q: usize| unsafe { V::load(stream.as_ptr().add(pad + i - q)) };
            let (quads, rest) = h.as_chunks::<4>();
            for (c, t) in quads.iter().enumerate() {
                let q = 4 * c;
                acc[0] = V::splat(t[0]).mul_adde(at(q), acc[0]);
                acc[1] = V::splat(t[1]).mul_adde(at(q + 1), acc[1]);
                acc[2] = V::splat(t[2]).mul_adde(at(q + 2), acc[2]);
                acc[3] = V::splat(t[3]).mul_adde(at(q + 3), acc[3]);
            }
            for (r, &t) in rest.iter().enumerate() {
                acc[0] = V::splat(t).mul_adde(at(4 * quads.len() + r), acc[0]);
            }
        }
        ((acc[0] + acc[1]) + (acc[2] + acc[3])).copy_to_slice(out);
    }
}
