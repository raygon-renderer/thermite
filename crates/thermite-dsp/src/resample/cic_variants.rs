//! Two CIC variants on wrapping integer lanes, lanes = channels: the sharpened decimator
//! of Kwentus, Jiang and Willson, and the non-recursive (cascaded FIR) form.
//!
//! **Sharpening.** Kaiser and Hamming's sharpening polynomial `$3H^2 - 2H^3$` applied to a
//! CIC `H` flattens the passband (the error near `$H = 1$` becomes quadratic) and deepens
//! the stopband (near `$H = 0$` it behaves as `$3H^2$`): J. F. Kaiser and R. W. Hamming,
//! "Sharpening the response of a symmetric nonrecursive filter by multiple use of the same
//! filter", IEEE Trans. ASSP 25(5), 1977; applied to CIC decimators by A. Y. Kwentus,
//! Z. Jiang and A. N. Willson, "Application of filter sharpening to cascaded
//! integrator-comb decimation filters", IEEE Trans. Signal Processing 45(2), 1997. With
//! `$\tau = N(RM - 1)/2$` the delay of `H`, the `$H^2$` term is delayed by `$\tau$` so the
//! two terms align:
//!
//! ```math
//! H_s(z) = 3 z^{-\tau} H^2(z) - 2 H^3(z),
//! \qquad H_s(e^{j\omega}) = e^{-3j\omega\tau} \bigl(3A^2 - 2A^3\bigr),
//! \quad A(\omega) = \left(\frac{\sin(\omega RM/2)}{RM \sin(\omega/2)}\right)^N .
//! ```
//!
//! **Non-recursive form.** With `$R = r_1 r_2 \cdots r_J$`, the boxcar factors as
//! `$\sum_{k<RM} z^{-k} = \sum_{a<r_1} z^{-a} \cdot \sum_{b<RM/r_1} z^{-b r_1}$`, and by the
//! noble identity the second factor moves past a decimation by `$r_1$`. So the CIC is `J`
//! FIR stages, stage `i` the integer filter `$(\sum_{k<r_i} z^{-k})^N$` (the last
//! `$(\sum_{k<r_J M} z^{-k})^N$`) followed by decimation by `$r_i$`: with every `$r_i = 2$`
//! each stage is the binomial `$(1 + z^{-1})^N$`. No integrator runs at the input rate,
//! and every stage's registers hold only that stage's true outputs.
//! [`CicFirInterpolator`] is the same factorization read backwards.

use alloc::vec;
use alloc::vec::Vec;

use thermite::prelude::*;

use super::cic::combs;

/// `n` as a vector, by repeated addition (no element conversion needed).
#[inline(always)]
fn count<V: NumericVector>(n: usize) -> V {
    let mut v = V::ZERO;
    for _ in 0..n {
        v += V::ONE;
    }
    v
}

/// The coefficients of `$(\sum_{k<len} z^{-k})^n$`, splatted.
#[thermite::dispatch(V, outline)]
fn boxcar_power<V: NumericVector>(len: usize, n: usize) -> Vec<V> {
    let mut h = vec![V::ONE];
    for _ in 0..n {
        let mut next = vec![V::ZERO; h.len() + len - 1];
        for (i, &c) in h.iter().enumerate() {
            for t in &mut next[i..i + len] {
                *t += c;
            }
        }
        h = next;
    }
    h
}

/// Sharpened CIC decimation by `R`, `N` stages, differential delay `M`, lanes = channels,
/// on wrapping integer lanes: Kaiser and Hamming's sharpening polynomial `$3H^2 - 2H^3$`
/// applied to the CIC `H` (J. F. Kaiser and R. W. Hamming, "Sharpening the response of a
/// symmetric nonrecursive filter by multiple use of the same filter", IEEE Trans. ASSP
/// 25(5), 1977), as A. Y. Kwentus, Z. Jiang and A. N. Willson apply it to CIC decimators
/// ("Application of filter sharpening to cascaded integrator-comb decimation filters",
/// IEEE Trans. Signal Processing 45(2), 1997). It flattens the passband (the error near
/// `$H = 1$` becomes quadratic) and deepens the stopband (`$3H^2$` near `$H = 0$`). The
/// `$H^2$` term is delayed by `$\tau = N(RM - 1)/2$`, the delay of `H`, so the terms align.
/// Outputs are `$y_k = (h_s * x)_{kR}$` for the integer filter
///
/// ```math
/// h_s = 3G\, z^{-\tau} h^{*2} - 2 h^{*3}, \qquad h = \Bigl(\sum_{k<RM} z^{-k}\Bigr)^N,\ G = (RM)^N,
/// ```
///
/// with response
///
/// ```math
/// H_s(e^{j\omega}) = G^3 e^{-3j\omega\tau} \bigl(3A^2 - 2A^3\bigr),
/// \quad A(\omega) = \left(\frac{\sin(\omega RM/2)}{RM \sin(\omega/2)}\right)^N,
/// ```
///
/// so the DC gain is `$G^3$` (divide by it for unit gain). Counting inputs from 0 since the
/// last [`reset`](Self::reset), the first input produces the first output, then every
/// `R`-th.
///
/// **Odd `N(RM - 1)`.** Then `$\tau$` is a half sample, and the `$H^2$` term is aligned by
/// the two-sample average instead: `$z^{-\tau}$` becomes `$z^{-(\tau - 1/2)}(1 + z^{-1})$`,
/// doubled to stay in integers, so
///
/// ```math
/// h_s = 3G\, z^{-(\tau - 1/2)} (1 + z^{-1})\, h^{*2} - 4 h^{*3}, \qquad
/// H_s(e^{j\omega}) = 2G^3 e^{-3j\omega\tau} \bigl(3 \cos(\omega/2) A^2 - 2A^3\bigr),
/// ```
///
/// DC gain `$2G^3$` ([`dc_gain`](Self::dc_gain)). The extra `$\cos(\omega/2)$` (in input-rate
/// radians) is the price of the half-sample alignment: at most `$1 - \cos(\pi / 2R) \approx
/// \pi^2 / 8R^2$` of droop below the output Nyquist rate `$\omega = \pi / R$`.
///
/// One cascade of `3N` integrators runs at the input rate. The output of its `2N`-th
/// stage, delayed (and in the odd case averaged), feeds `2N` combs and the last stage
/// feeds `3N` combs, both at the output rate. The output is exact when the lanes hold
/// `$\lceil 3N \log_2(RM) + \log_2 5 \rceil + B_{in}$` bits (`$\sum |h_s| \le 5 G^3$`, one
/// bit more in the odd case, `$\sum |h_s| \le 10 G^3$`). The registers may wrap on the way.
#[derive(Debug, Clone)]
pub struct SharpenedCicDecimator<V, const N: usize> {
    integ: Vec<V>,
    /// The delay matching of the `2N`-th integrator's output.
    align: Align<V>,
    comb2: Vec<V>,
    comb3: Vec<V>,
    pos: usize,
    /// `3G`.
    gain: V,
    /// `$G^3$` or `$2G^3$`.
    dc: V,
    delay: usize,
    factor: usize,
    wait: usize,
}

/// The sharpened filter's delay matching: `$z^{-\tau}$` (a ring of `$\tau$` samples) or, for
/// a half-sample `$\tau$`, `$z^{-(\tau - 1/2)} (1 + z^{-1})$` (the ring plus one register).
#[derive(Debug, Clone)]
struct Align<V> {
    ring: Vec<V>,
    rpos: usize,
    odd: bool,
    prev: V,
}

impl<V: NumericVector> Align<V> {
    /// The alignment for `N` stages at `$RM$` = `rm`, and the gains `(3G, G^3 or 2G^3)`.
    #[inline(always)]
    fn new(stages: usize, rm: usize) -> (Self, V, V) {
        let twice = stages * (rm - 1);
        let odd = !twice.is_multiple_of(2);
        let rm_v = count::<V>(rm);
        let mut g = V::ONE;
        for _ in 0..stages {
            g *= rm_v;
        }
        let g3 = g * g * g;
        let align = Self { ring: vec![V::ZERO; twice / 2], rpos: 0, odd, prev: V::ZERO };
        (align, g + g + g, if odd { g3 + g3 } else { g3 })
    }

    /// The `$H^3$` term's weight's magnitude: 2, or 4 in the odd case.
    #[inline(always)]
    fn times_cubic(&self, b: V) -> V {
        let b2 = b + b;
        if self.odd { b2 + b2 } else { b2 }
    }

    #[inline(always)]
    fn push(&mut self, v: V) -> V {
        let d = if self.ring.is_empty() {
            v
        } else {
            let old = core::mem::replace(&mut self.ring[self.rpos], v);
            self.rpos = if self.rpos + 1 == self.ring.len() { 0 } else { self.rpos + 1 };
            old
        };
        if self.odd {
            let s = d + self.prev;
            self.prev = d;
            s
        } else {
            d
        }
    }

    #[inline(always)]
    fn reset(&mut self) {
        self.ring.fill(V::ZERO);
        (self.rpos, self.prev) = (0, V::ZERO);
    }
}

impl<V: NumericVector, const N: usize> SharpenedCicDecimator<V, N> {
    /// A sharpened decimator by `factor` with differential delay `delay`, at rest.
    ///
    /// # Panics
    ///
    /// If `N`, `factor` or `delay` is zero, or `3 N * delay` or `factor * delay` overflows `usize`.
    #[inline(always)]
    pub fn new(factor: usize, delay: usize) -> Self {
        assert!(N > 0 && factor > 0 && delay > 0, "need stages, a factor and a delay");
        let (align, gain, dc) = Align::new(N, super::checked_len(factor, delay));
        Self {
            integ: vec![V::ZERO; 3 * N],
            align,
            comb2: vec![V::ZERO; super::checked_len(2 * N, delay)],
            comb3: vec![V::ZERO; super::checked_len(3 * N, delay)],
            pos: 0,
            gain,
            dc,
            delay,
            factor,
            wait: 0,
        }
    }

    /// The DC gain: `$G^3$`, or `$2G^3$` when `N(RM - 1)` is odd.
    #[inline(always)]
    pub fn dc_gain(&self) -> V {
        self.dc
    }

    /// How many outputs the next `inputs` inputs produce.
    #[inline(always)]
    pub fn outputs_for(&self, inputs: usize) -> usize {
        if inputs > self.wait { (inputs - self.wait - 1) / self.factor + 1 } else { 0 }
    }

    /// Feeds `x` and writes the outputs it completes to the front of `y`, returning how
    /// many.
    ///
    /// # Panics
    ///
    /// If `y` is shorter than [`outputs_for`](Self::outputs_for)`(x.len())`.
    #[inline(always)]
    pub fn process(&mut self, x: &[V], y: &mut [V]) -> usize {
        assert!(y.len() >= self.outputs_for(x.len()), "output too short");
        sharpened_block(self, x, y)
    }

    /// Clears the state, so the next input produces an output.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.integ.fill(V::ZERO);
        self.align.reset();
        self.comb2.fill(V::ZERO);
        self.comb3.fill(V::ZERO);
        (self.pos, self.wait) = (0, 0);
    }
}

#[thermite::dispatch(V, outline)]
fn sharpened_block<V: NumericVector, const N: usize>(d: &mut SharpenedCicDecimator<V, N>, x: &[V], y: &mut [V]) -> usize {
    let mut out = 0;
    // The integrators, counter and comb position live in registers for the block.
    let mut integ = [[V::ZERO; N]; 3];
    for (k, &s) in d.integ.iter().enumerate() {
        integ[k / N][k % N] = s;
    }
    let (mut wait, mut pos) = (d.wait, d.pos);
    for &v in x {
        let mut acc = v;
        for s in integ[0].iter_mut() {
            *s += acc;
            acc = *s;
        }
        for s in integ[1].iter_mut() {
            *s += acc;
            acc = *s;
        }
        let two = d.align.push(acc);
        for s in integ[2].iter_mut() {
            *s += acc;
            acc = *s;
        }
        if wait == 0 {
            let a = combs(&mut d.comb2, d.delay, pos, two);
            let b = combs(&mut d.comb3, d.delay, pos, acc);
            pos = if pos + 1 == d.delay { 0 } else { pos + 1 };
            y[out] = d.gain * a - d.align.times_cubic(b);
            out += 1;
            wait = d.factor;
        }
        wait -= 1;
    }
    for (k, s) in d.integ.iter_mut().enumerate() {
        *s = integ[k / N][k % N];
    }
    (d.wait, d.pos) = (wait, pos);
    out
}

/// One FIR decimation stage with integer taps (lanes = channels).
#[derive(Debug, Clone)]
struct IntFirStage<V> {
    /// Taps reversed, oldest input first.
    taps: Vec<V>,
    factor: usize,
    hist: Vec<V>,
    pos: usize,
    wait: usize,
}

impl<V: NumericVector> IntFirStage<V> {
    #[inline(always)]
    fn new(taps: Vec<V>, factor: usize) -> Self {
        let k = taps.len();
        let mut taps = taps;
        taps.reverse();
        Self { taps, factor, hist: vec![V::ZERO; 2 * k], pos: 0, wait: 0 }
    }

    #[inline(always)]
    fn outputs_for(&self, inputs: usize) -> usize {
        if inputs > self.wait { (inputs - self.wait - 1) / self.factor + 1 } else { 0 }
    }

    #[inline(always)]
    fn reset(&mut self) {
        self.hist.fill(V::ZERO);
        (self.pos, self.wait) = (0, 0);
    }
}

/// `sum_i a[i] b[i]` in four chains, wrapping.
#[inline(always)]
fn int_dot<V: NumericVector>(a: &[V], b: &[V]) -> V {
    let ((ca, ra), (cb, rb)) = (a.as_chunks::<4>(), b.as_chunks::<4>());
    let mut acc = [V::ZERO; 4];
    for (a, b) in ca.iter().zip(cb) {
        acc[0] += a[0] * b[0];
        acc[1] += a[1] * b[1];
        acc[2] += a[2] * b[2];
        acc[3] += a[3] * b[3];
    }
    for (a, b) in ra.iter().zip(rb) {
        acc[0] += *a * *b;
    }
    (acc[0] + acc[1]) + (acc[2] + acc[3])
}

#[thermite::dispatch(V, outline)]
fn int_fir_block<V: NumericVector>(d: &mut IntFirStage<V>, x: &[V], y: &mut [V]) -> usize {
    let k = d.taps.len();
    let mut out = 0;
    for &v in x {
        d.hist[d.pos] = v;
        d.hist[d.pos + k] = v;
        d.pos = if d.pos + 1 == k { 0 } else { d.pos + 1 };
        if d.wait == 0 {
            y[out] = int_dot(&d.taps, &d.hist[d.pos..d.pos + k]);
            out += 1;
            d.wait = d.factor;
        }
        d.wait -= 1;
    }
    out
}

/// A CIC decimator in non-recursive form, lanes = channels, on wrapping integer lanes:
/// decimation by `$R = r_1 \cdots r_J$` as `J` FIR stages, stage `i` filtering with
/// `$(\sum_{k<r_i} z^{-k})^N$` (the last with `$(\sum_{k<r_J M} z^{-k})^N$`) and keeping every
/// `$r_i$`-th output. The boxcar factors as `$\sum_{k<RM} z^{-k} = \sum_{a<r_1} z^{-a}
/// \sum_{b<RM/r_1} z^{-b r_1}$`, and by the noble identity the second factor moves past
/// the decimation by `$r_1$`. Repeating gives the stages. With every `$r_i = 2$` the stages
/// are the binomials `$(1 + z^{-1})^N$`, the classic power-of-two form.
///
/// The outputs equal [`CicDecimator`](super::CicDecimator)'s with the same `N`, `R`,
/// `M` bit for bit, `$(h * x)_{kR}$` with the first input producing the first output, but
/// nothing is recursive (no integrator accumulates and wraps) and each stage only
/// computes the outputs it keeps. Every stage holds its own true outputs, so earlier
/// stages need fewer bits: stage `i` needs `$\lceil N \log_2(r_1 \cdots r_i) \rceil +
/// B_{in}$` (`M` included in the last).
#[derive(Debug, Clone)]
pub struct CicFirDecimator<V> {
    stages: Vec<IntFirStage<V>>,
    /// Outputs of every stage but the last.
    bufs: Vec<Vec<V>>,
    factor: usize,
}

impl<V: NumericVector> CicFirDecimator<V> {
    /// A decimator by the product of `factors` (in order, first at the input rate), `N =
    /// stages`, differential delay `delay` (folded into the last stage), at rest.
    ///
    /// # Panics
    ///
    /// If `stages` or `delay` is zero, `factors` is empty, any factor is zero, or their product
    /// overflows `usize`.
    // RULE ZERO: construction only. The tap products are the dispatched `boxcar_power`.
    pub fn new(stages: usize, factors: &[usize], delay: usize) -> Self {
        assert!(stages > 0 && delay > 0 && !factors.is_empty(), "need stages, factors and a delay");
        assert!(factors.iter().all(|&r| r > 0), "factors must be nonzero");
        let j = factors.len();
        let built: Vec<IntFirStage<V>> = factors
            .iter()
            .enumerate()
            .map(|(i, &r)| {
                let len = if i + 1 == j { r * delay } else { r };
                IntFirStage::new(boxcar_power::<V>(len, stages), r)
            })
            .collect();
        Self {
            stages: built,
            bufs: vec![Vec::new(); j - 1],
            factor: factors.iter().fold(1, |p, &r| super::checked_len(p, r)),
        }
    }

    /// The overall decimation factor `R`.
    #[inline(always)]
    pub fn factor(&self) -> usize {
        self.factor
    }

    /// How many outputs the next `inputs` inputs produce.
    #[inline(always)]
    pub fn outputs_for(&self, inputs: usize) -> usize {
        self.stages.iter().fold(inputs, |n, s| s.outputs_for(n))
    }

    /// Feeds `x` and writes the outputs it completes to the front of `y`, returning how
    /// many.
    ///
    /// # Panics
    ///
    /// If `y` is shorter than [`outputs_for`](Self::outputs_for)`(x.len())`.
    // RULE ZERO: drives the dispatched `int_fir_block` stage by stage, no `V` arithmetic.
    pub fn process(&mut self, x: &[V], y: &mut [V]) -> usize {
        assert!(y.len() >= self.outputs_for(x.len()), "output too short");
        let j = self.stages.len();
        if j == 1 {
            return int_fir_block(&mut self.stages[0], x, y);
        }
        let n = self.stages[0].outputs_for(x.len());
        self.bufs[0].resize(n, V::ZERO);
        int_fir_block(&mut self.stages[0], x, &mut self.bufs[0]);
        for i in 1..j - 1 {
            let (done, rest) = self.bufs.split_at_mut(i);
            let n = self.stages[i].outputs_for(done[i - 1].len());
            rest[0].resize(n, V::ZERO);
            int_fir_block(&mut self.stages[i], &done[i - 1], &mut rest[0]);
        }
        int_fir_block(&mut self.stages[j - 1], &self.bufs[j - 2], y)
    }

    /// Clears the state, so the next input produces an output.
    #[inline(always)]
    pub fn reset(&mut self) {
        for s in &mut self.stages {
            s.reset();
        }
    }
}

/// One FIR interpolation stage with integer taps (lanes = channels), polyphase.
#[derive(Debug, Clone)]
struct IntInterpStage<V> {
    /// `factor` branches of `len` taps each, each reversed (oldest input first).
    branches: Vec<V>,
    factor: usize,
    len: usize,
    hist: Vec<V>,
    pos: usize,
}

impl<V: NumericVector> IntInterpStage<V> {
    #[inline(always)]
    fn new(h: &[V], factor: usize) -> Self {
        let len = h.len().div_ceil(factor);
        let mut branches = vec![V::ZERO; factor * len];
        for p in 0..factor {
            for j in 0..len {
                if let Some(&t) = h.get(p + j * factor) {
                    branches[p * len + (len - 1 - j)] = t;
                }
            }
        }
        Self { branches, factor, len, hist: vec![V::ZERO; 2 * len], pos: 0 }
    }

    #[inline(always)]
    fn reset(&mut self) {
        self.hist.fill(V::ZERO);
        self.pos = 0;
    }
}

#[thermite::dispatch(V, outline)]
fn int_interp_block<V: NumericVector>(d: &mut IntInterpStage<V>, x: &[V], y: &mut [V]) {
    let (len, l) = (d.len, d.factor);
    for (&v, out) in x.iter().zip(y.chunks_exact_mut(l)) {
        d.hist[d.pos] = v;
        d.hist[d.pos + len] = v;
        d.pos = if d.pos + 1 == len { 0 } else { d.pos + 1 };
        let window = &d.hist[d.pos..d.pos + len];
        for (o, branch) in out.iter_mut().zip(d.branches.chunks_exact(len)) {
            *o = int_dot(branch, window);
        }
    }
}

/// A CIC interpolator in non-recursive form, lanes = channels, on wrapping integer lanes:
/// interpolation by `$R = r_1 \cdots r_J$` as `J` stages, stage `i` stuffing by `$r_i$` and
/// filtering with `$(\sum_{k<r_i} z^{-k})^N$`, the first (at the input rate) with
/// `$(\sum_{k<r_1 M} z^{-k})^N$`. This is the decimator's factorization read backwards:
/// `$\sum_{k<RM} z^{-k} = \sum_{b<r_1 M} z^{-b R / r_1} \sum_{a<R/r_1} z^{-a}$`, and the first
/// factor moves ahead of the upsampling by `$R / r_1$`. Each stage runs polyphase (the
/// stuffed zeros are never multiplied).
///
/// The outputs equal [`CicInterpolator`](super::CicInterpolator)'s with the same `N`, `R`,
/// `M` bit for bit: each input produces `R` outputs, `upfirdn(h, x, R, 1)` for the boxcar
/// cascade `h`.
#[derive(Debug, Clone)]
pub struct CicFirInterpolator<V> {
    stages: Vec<IntInterpStage<V>>,
    /// Outputs of every stage but the last.
    bufs: Vec<Vec<V>>,
    factor: usize,
}

impl<V: NumericVector> CicFirInterpolator<V> {
    /// An interpolator by the product of `factors` (in order, first at the input rate),
    /// `N = stages`, differential delay `delay` (folded into the first stage), at rest.
    ///
    /// # Panics
    ///
    /// If `stages` or `delay` is zero, `factors` is empty, any factor is zero, or their product
    /// overflows `usize`.
    // RULE ZERO: construction only. The tap products are the dispatched `boxcar_power`.
    pub fn new(stages: usize, factors: &[usize], delay: usize) -> Self {
        assert!(stages > 0 && delay > 0 && !factors.is_empty(), "need stages, factors and a delay");
        assert!(factors.iter().all(|&r| r > 0), "factors must be nonzero");
        let built: Vec<IntInterpStage<V>> = factors
            .iter()
            .enumerate()
            .map(|(i, &r)| {
                let len = if i == 0 { r * delay } else { r };
                IntInterpStage::new(&boxcar_power::<V>(len, stages), r)
            })
            .collect();
        Self {
            stages: built,
            bufs: vec![Vec::new(); factors.len() - 1],
            factor: factors.iter().fold(1, |p, &r| super::checked_len(p, r)),
        }
    }

    /// The overall interpolation factor `R`.
    #[inline(always)]
    pub fn factor(&self) -> usize {
        self.factor
    }

    /// Feeds `x` and writes its `x.len() * factor` outputs to the front of `y`.
    ///
    /// # Panics
    ///
    /// If `y` is shorter than `x.len() * factor`.
    // RULE ZERO: drives the dispatched `int_interp_block` stage by stage, no `V`
    // arithmetic.
    pub fn process(&mut self, x: &[V], y: &mut [V]) {
        assert!(super::holds_product(y.len(), x.len(), self.factor), "output too short");
        let j = self.stages.len();
        if j == 1 {
            int_interp_block(&mut self.stages[0], x, y);
            return;
        }
        self.bufs[0].resize(x.len() * self.stages[0].factor, V::ZERO);
        int_interp_block(&mut self.stages[0], x, &mut self.bufs[0]);
        for i in 1..j - 1 {
            let (done, rest) = self.bufs.split_at_mut(i);
            rest[0].resize(done[i - 1].len() * self.stages[i].factor, V::ZERO);
            int_interp_block(&mut self.stages[i], &done[i - 1], &mut rest[0]);
        }
        int_interp_block(&mut self.stages[j - 1], &self.bufs[j - 2], y);
    }

    /// Clears the state.
    #[inline(always)]
    pub fn reset(&mut self) {
        for s in &mut self.stages {
            s.reset();
        }
    }
}

/// Sharpened CIC interpolation by `R`, `N` stages, differential delay `M`, lanes =
/// channels, on wrapping integer lanes: each input produces `R` outputs,
/// `upfirdn(h_s, x, R, 1)` for the same sharpened filter `$h_s$` as
/// [`SharpenedCicDecimator`] (with its half-sample form when `N(RM - 1)` is odd), so the
/// gain per output is [`dc_gain`](Self::dc_gain)` / R`.
///
/// The structure is the decimator's transposed: with `$C$` a comb, `$I$` an integrator and
/// `$S$` the zero stuffing, `$3G z^{-\tau} I^{2N} S C^{2N} - 2 I^{3N} S C^{3N} = I^{2N}
/// \bigl(3G z^{-\tau} S c - 2 I^N S C^N c\bigr)$` with `$c = C^{2N} x$`: `3N` combs at the
/// input rate, `3N` integrators and the `$\tau$`-sample alignment at the output rate. Every
/// operation is a wrapping integer one, so the result is exact modulo the lane width. The
/// widths of [`SharpenedCicDecimator`] suffice for the output.
#[derive(Debug, Clone)]
pub struct SharpenedCicInterpolator<V, const N: usize> {
    /// `2N` combs then `N` more, `M` samples each.
    comb: Vec<V>,
    pos: usize,
    /// `N` integrators on the cubic branch, then `2N` shared ones.
    integ: Vec<V>,
    align: Align<V>,
    gain: V,
    dc: V,
    delay: usize,
    factor: usize,
}

impl<V: NumericVector, const N: usize> SharpenedCicInterpolator<V, N> {
    /// A sharpened interpolator by `factor` with differential delay `delay`, at rest.
    ///
    /// # Panics
    ///
    /// If `N`, `factor` or `delay` is zero, or `3 N * delay` or `factor * delay` overflows `usize`.
    #[inline(always)]
    pub fn new(factor: usize, delay: usize) -> Self {
        assert!(N > 0 && factor > 0 && delay > 0, "need stages, a factor and a delay");
        let (align, gain, dc) = Align::new(N, super::checked_len(factor, delay));
        Self {
            comb: vec![V::ZERO; super::checked_len(3 * N, delay)],
            pos: 0,
            integ: vec![V::ZERO; 3 * N],
            align,
            gain,
            dc,
            delay,
            factor,
        }
    }

    /// The DC gain of the filter: `$G^3$`, or `$2G^3$` when `N(RM - 1)` is odd (each output
    /// carries it over `R`).
    #[inline(always)]
    pub fn dc_gain(&self) -> V {
        self.dc
    }

    /// Feeds `x` and writes its `x.len() * factor` outputs to the front of `y`.
    ///
    /// # Panics
    ///
    /// If `y` is shorter than `x.len() * factor`.
    #[inline(always)]
    pub fn process(&mut self, x: &[V], y: &mut [V]) {
        assert!(super::holds_product(y.len(), x.len(), self.factor), "output too short");
        sharpened_interp_block(self, x, y);
    }

    /// Clears the state.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.comb.fill(V::ZERO);
        self.integ.fill(V::ZERO);
        self.align.reset();
        self.pos = 0;
    }
}

#[thermite::dispatch(V, outline)]
fn sharpened_interp_block<V: NumericVector, const N: usize>(d: &mut SharpenedCicInterpolator<V, N>, x: &[V], y: &mut [V]) {
    let r = d.factor;
    let (c2, c1) = d.comb.split_at_mut(2 * N * d.delay);
    let (i1, i2) = d.integ.split_at_mut(N);
    for (&v, out) in x.iter().zip(y.chunks_exact_mut(r)) {
        let c = combs(c2, d.delay, d.pos, v);
        let e = combs(c1, d.delay, d.pos, c);
        d.pos = if d.pos + 1 == d.delay { 0 } else { d.pos + 1 };
        for (p, o) in out.iter_mut().enumerate() {
            // The stuffed samples: the comb outputs at the first of the R, zeros after.
            let (sc, se) = if p == 0 { (c, e) } else { (V::ZERO, V::ZERO) };
            let a = d.align.push(sc);
            let mut f = se;
            for s in i1.iter_mut() {
                *s += f;
                f = *s;
            }
            let mut acc = d.gain * a - d.align.times_cubic(f);
            for s in i2.iter_mut() {
                *s += acc;
                acc = *s;
            }
            *o = acc;
        }
    }
}
