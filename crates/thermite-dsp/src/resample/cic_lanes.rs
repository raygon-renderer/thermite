//! CIC decimation and interpolation of one stream with time in lanes, on wrapping integer
//! lanes: the integrators are prefix sums across the lanes of a block
//! ([`prefix_sum_carry`]) with the running state carried from block to block, and the
//! combs are lane-wise differences `$u_k - u_{k-M}$` read from a buffer. Every operation is
//! a wrapping add or subtract, so the outputs equal those of the lanes = channels
//! [`CicDecimator`](super::CicDecimator) / [`CicInterpolator`](super::CicInterpolator)
//! run on the same samples bit for bit (both compute the same residues modulo the lane
//! width).
//!
//! The interpolator runs its first integrator at the low rate: integrating the
//! zero-stuffed comb output `$c$` gives `$I_t = \sum_{nR \le t} c_n$`, the low-rate prefix
//! sum of `$c$` held `R` times, so only `N - 1` integrators run at the output rate.

use alloc::vec::Vec;

use thermite::generic_array::GenericArray;
use thermite::prelude::*;

use crate::scan::prefix_sum_carry;

#[inline(always)]
#[thermite::no_panic]
fn zero<V: NumericVector>() -> V::Element {
    V::ZERO.extractv(0)
}

/// Runs `v` through the integrators `carry` (prefix sums with carries), each left at lane
/// `last`. The carries stay scalar: a splatted carry (`$c' = c +$` the broadcast last lane)
/// adds two shuffles per stage to a ladder that is already shuffle-bound.
#[inline(always)]
#[thermite::no_panic]
fn integrate<V: NumericVector>(carry: &mut [V::Element], v: V, last: usize) -> V {
    let mut v = v;
    for c in carry.iter_mut() {
        v = prefix_sum_carry(v, *c);
        // Callers pass `last < LANES`.
        *c = v.extractv(last.min(V::LANES - 1));
    }
    v
}

/// `buf` through the integrators `carry`, in place.
#[thermite::dispatch(V, outline)]
#[thermite::no_panic]
fn integrate_in_place<V: NumericVector>(carry: &mut [V::Element], buf: &mut [V::Element]) {
    let w = V::LANES;
    let mut chunks = buf.chunks_exact_mut(w);
    for chunk in &mut chunks {
        integrate(carry, V::from_slice(chunk), w - 1).copy_to_slice(chunk);
    }
    let tail = chunks.into_remainder();
    if !tail.is_empty() {
        let mut stage: GenericArray<V::Element, V::Lanes> = GenericArray::default();
        for (s, &t) in stage.iter_mut().zip(tail.iter()) {
            *s = t;
        }
        integrate(carry, V::from_slice(&stage), tail.len() - 1).copy_to_slice(&mut stage);
        for (t, &s) in tail.iter_mut().zip(stage.iter()) {
            *t = s;
        }
    }
}

/// The comb cascade over `buf` in place: `N = comb.len() / m` passes of `$u_k - u_{k-m}$`,
/// each stage's last `m` inputs kept in its slice of `comb` (oldest first). `ext` is
/// scratch.
#[thermite::dispatch(V, outline)]
fn comb_passes<V: NumericVector>(comb: &mut [V::Element], m: usize, buf: &mut [V::Element], ext: &mut Vec<V::Element>) {
    let (w, n) = (V::LANES, buf.len());
    if n == 0 {
        return;
    }
    let z = zero::<V>();
    let span = n.div_ceil(w) * w;
    for hist in comb.chunks_exact_mut(m) {
        ext.clear();
        ext.extend_from_slice(hist);
        ext.extend_from_slice(buf);
        hist.copy_from_slice(&ext[n..n + m]);
        ext.resize(m + span, z);
        let mut i = 0;
        while i + w <= n {
            let d = V::from_slice(&ext[i + m..i + m + w]) - V::from_slice(&ext[i..i + w]);
            d.copy_to_slice(&mut buf[i..i + w]);
            i += w;
        }
        if i < n {
            let d = V::from_slice(&ext[i + m..i + m + w]) - V::from_slice(&ext[i..i + w]);
            let mut stage: GenericArray<V::Element, V::Lanes> = GenericArray::default();
            d.copy_to_slice(&mut stage);
            buf[i..].copy_from_slice(&stage[..n - i]);
        }
    }
}

/// The integrators over `x`, keeping every `factor`-th integrator output (the first after
/// `*wait` more inputs) at the front of `y`. Returns how many.
#[thermite::dispatch(V, outline)]
#[thermite::no_panic]
fn integrate_and_pick<V: NumericVector>(
    carry: &mut [V::Element],
    factor: usize,
    wait: &mut usize,
    x: &[V::Element],
    y: &mut [V::Element],
) -> usize {
    let w = V::LANES;
    let mut out = 0;
    let mut at = *wait;
    let mut chunks = x.chunks_exact(w);
    // `process` checked `y` against `outputs_for`.
    for chunk in &mut chunks {
        let v = integrate(carry, V::from_slice(chunk), w - 1);
        while at < w {
            if let Some(o) = y.get_mut(out) {
                *o = v.extractv(at);
            }
            out += 1;
            at += factor;
        }
        at -= w;
    }
    let tail = chunks.remainder();
    if !tail.is_empty() {
        let mut stage: GenericArray<V::Element, V::Lanes> = GenericArray::default();
        for (s, &t) in stage.iter_mut().zip(tail.iter()) {
            *s = t;
        }
        let v = integrate(carry, V::from_slice(&stage), tail.len() - 1);
        while at < tail.len() {
            if let Some(o) = y.get_mut(out) {
                *o = v.extractv(at);
            }
            out += 1;
            at += factor;
        }
        at -= tail.len();
    }
    *wait = at;
    out
}

/// CIC decimation of one stream by `R`, `N` stages, differential delay `M`, with time in
/// lanes, on wrapping integer lanes: outputs `$y_k = (h * x)_{kR}$` for the boxcar cascade
/// `$h = (\sum_{k < RM} z^{-k})^N$`, counting inputs from 0 since the last
/// [`reset`](Self::reset), the first input producing the first output. Bit-identical to
/// [`CicDecimator`](super::CicDecimator) on the same samples. The register width needed
/// is [`cic_register_bits`](super::cic_register_bits).
///
/// The integrators run at the input rate as `$\log_2$ LANES`-step prefix sums
/// ([`prefix_sum_carry`]). The combs run at the output rate over the block's outputs.
#[derive(Debug, Clone)]
pub struct CicStreamDecimator<V: NumericVector, const N: usize> {
    integ: [V::Element; N],
    /// `N` comb histories of `M` samples, oldest first.
    comb: Vec<V::Element>,
    delay: usize,
    factor: usize,
    wait: usize,
    ext: Vec<V::Element>,
}

#[thermite::no_panic_all]
impl<V: NumericVector, const N: usize> CicStreamDecimator<V, N> {
    /// A decimator by `factor` with differential delay `delay`, at rest.
    ///
    /// # Panics
    ///
    /// If `N`, `factor` or `delay` is zero, or `N * delay` overflows `usize`.
    #[inline(always)]
    #[may_panic]
    pub fn new(factor: usize, delay: usize) -> Self {
        assert!(N > 0 && factor > 0 && delay > 0, "need stages, a factor and a delay");
        let z = zero::<V>();
        Self {
            integ: [z; N],
            comb: alloc::vec![z; super::checked_len(N, delay)],
            delay,
            factor,
            wait: 0,
            ext: Vec::new(),
        }
    }

    /// How many outputs the next `inputs` inputs produce.
    #[inline(always)]
    pub fn outputs_for(&self, inputs: usize) -> usize {
        // `new` rejects a zero factor.
        if inputs > self.wait { (inputs - self.wait - 1) / self.factor.max(1) + 1 } else { 0 }
    }

    /// Feeds `x` and writes the outputs it completes to the front of `y`, returning how
    /// many.
    ///
    /// # Panics
    ///
    /// If `y` is shorter than [`outputs_for`](Self::outputs_for)`(x.len())`.
    #[inline(always)]
    #[may_panic]
    pub fn process(&mut self, x: &[V::Element], y: &mut [V::Element]) -> usize {
        assert!(y.len() >= self.outputs_for(x.len()), "output too short");
        let out = integrate_and_pick::<V>(&mut self.integ, self.factor, &mut self.wait, x, y);
        comb_passes::<V>(&mut self.comb, self.delay, &mut y[..out], &mut self.ext);
        out
    }

    /// Clears the state, so the next input produces an output.
    #[inline(always)]
    pub fn reset(&mut self) {
        let z = zero::<V>();
        self.integ = [z; N];
        self.comb.fill(z);
        self.wait = 0;
    }
}

/// CIC interpolation of one stream by `R`, `N` stages, differential delay `M`, with time
/// in lanes, on wrapping integer lanes: each input produces `R` outputs,
/// `upfirdn(h, x, R, 1)` for the boxcar cascade `h`. Bit-identical to
/// [`CicInterpolator`](super::CicInterpolator) on the same samples, with stage widths as
/// [`cic_interpolator_bits`](super::cic_interpolator_bits).
///
/// The combs and the first integrator run at the input rate, the other `N - 1`
/// integrators at the output rate as prefix sums ([`prefix_sum_carry`]).
#[derive(Debug, Clone)]
pub struct CicStreamInterpolator<V: NumericVector, const N: usize> {
    integ: [V::Element; N],
    comb: Vec<V::Element>,
    delay: usize,
    factor: usize,
    low: Vec<V::Element>,
    ext: Vec<V::Element>,
}

#[thermite::no_panic_all]
impl<V: NumericVector, const N: usize> CicStreamInterpolator<V, N> {
    /// An interpolator by `factor` with differential delay `delay`, at rest.
    ///
    /// # Panics
    ///
    /// If `N`, `factor` or `delay` is zero, or `N * delay` overflows `usize`.
    #[inline(always)]
    #[may_panic]
    pub fn new(factor: usize, delay: usize) -> Self {
        assert!(N > 0 && factor > 0 && delay > 0, "need stages, a factor and a delay");
        let z = zero::<V>();
        Self {
            integ: [z; N],
            comb: alloc::vec![z; super::checked_len(N, delay)],
            delay,
            factor,
            low: Vec::new(),
            ext: Vec::new(),
        }
    }

    /// Feeds `x` and writes its `x.len() * factor` outputs to the front of `y`.
    ///
    /// # Panics
    ///
    /// If `y` is shorter than `x.len() * factor`.
    // RULE ZERO: element copies and the dispatched `comb_passes` and
    // `integrate_in_place`, no `V` arithmetic.
    #[may_panic]
    pub fn process(&mut self, x: &[V::Element], y: &mut [V::Element]) {
        let r = self.factor;
        assert!(super::holds_product(y.len(), x.len(), r), "output too short");
        self.low.clear();
        self.low.extend_from_slice(x);
        comb_passes::<V>(&mut self.comb, self.delay, &mut self.low, &mut self.ext);
        integrate_in_place::<V>(&mut self.integ[..1], &mut self.low);
        for (out, &v) in y.chunks_exact_mut(r).zip(&self.low) {
            out.fill(v);
        }
        integrate_in_place::<V>(&mut self.integ[1..], &mut y[..x.len() * r]);
    }

    /// Clears the state.
    #[inline(always)]
    pub fn reset(&mut self) {
        let z = zero::<V>();
        self.integ = [z; N];
        self.comb.fill(z);
    }
}
