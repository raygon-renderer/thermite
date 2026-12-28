//! Streaming (causal, fixed-rate) stationary wavelet transform and MODWT.

use alloc::vec;
use alloc::vec::Vec;

use thermite::prelude::*;

use super::wavelet::{Dwt, StepKind};
use super::wavelet_stream::Subbands;

/// `[lo, hi]` hull of two ranges.
#[inline(always)]
#[thermite::no_panic]
fn hull(a: (isize, isize), b: (isize, isize)) -> (isize, isize) {
    (a.0.min(b.0), a.1.max(b.1))
}

/// The positions the outputs of one stationary level at dilation `dil` depend on, relative
/// to the output position: `(analysis approx, analysis detail, synthesis output)`. Analysis
/// reads the level input, and synthesis reads both coefficient bands.
#[thermite::no_panic]
fn level_ranges<E: FloatElement>(dwt: &Dwt<E>, dil: usize) -> ((isize, isize), (isize, isize), (isize, isize)) {
    let dil = dil as isize;
    let taps = |o: isize, two: bool| {
        let a = 2 * dil * o;
        (a.min(a + if two { 2 * dil } else { 0 }), a.max(a + if two { 2 * dil } else { 0 }))
    };
    let shift = |r: (isize, isize), t: (isize, isize)| (r.0 + t.0, r.1 + t.1);
    // Analysis: s_m starts as x_m, d_m as x_{m + D}.
    let (mut s, mut d) = ((0, 0), (dil, dil));
    for st in dwt.steps() {
        let t = taps(st.offset, st.coefs[1] != E::ZERO);
        match st.kind {
            StepKind::Predict => d = hull(d, shift(s, t)),
            StepKind::Update => s = hull(s, shift(d, t)),
        }
    }
    // Synthesis: positions of the approximation (x) and detail (y) coefficients.
    let (mut x, mut y) = ((0, 0), (0, 0));
    for st in dwt.steps().iter().rev() {
        let t = taps(st.offset, st.coefs[1] != E::ZERO);
        match st.kind {
            StepKind::Predict => y = hull(y, shift(x, t)),
            StepKind::Update => x = hull(x, shift(y, t)),
        }
    }
    // The output averages x_m with the detail-role estimate at m - D.
    let out = hull(x, (y.0 - dil, y.1 - dil));
    (s, d, out)
}

/// Lookahead `max(hi, 0)` and history `max(hi, 0) - min(lo, 0)` of a range.
#[thermite::no_panic]
fn look(r: (isize, isize)) -> (usize, usize) {
    let a = r.1.max(0) as usize;
    (a, a + (-r.0.min(0)) as usize)
}

#[derive(Debug, Clone)]
struct AnalysisLevel<V> {
    /// The last `hist` inputs (zeros before the stream).
    hist: Vec<V>,
    dil: usize,
    look: usize,
}

/// Streaming stationary wavelet transform (or MODWT) analysis, causal and fixed-rate, lanes =
/// channels.
///
/// Every call takes `b` samples and appends `b` coefficients to every band. The signal is
/// taken as zero before the stream starts (zero initial state) and never ends, so each
/// level is a fixed-delay linear filter: coefficient `k` of detail band `j` is the
/// whole-signal coefficient at sample position `k - delay(j)` ([`delay`](Self::delay)), and
/// the approximation band has delay `delay(levels)`. On the zero-padded signal those
/// coefficients equal [`Dwt::swt_forward`] (or [`Dwt::modwt_forward`]) bit for bit wherever
/// the circular transform does not wrap (zero padding at least the filters' support on
/// both sides). Each call recomputes a short history window per level with the
/// whole-signal kernels. The window grows with the dilation `$2^{j-1}$`.
#[derive(Debug, Clone)]
pub struct SwtAnalyzer<V: FloatVector> {
    dwt: Dwt<V::Element>,
    scales: [V::Element; 4],
    levels: Vec<AnalysisLevel<V>>,
    x: Vec<V>,
    d: Vec<V>,
    cur: Vec<V>,
}

impl<V: FloatVector> SwtAnalyzer<V> {
    /// A streaming [`Dwt::swt_forward`] of `levels` levels.
    ///
    /// # Panics
    ///
    /// If `levels` is 0 or above 24.
    // RULE ZERO: construction only. Forwards to `build`.
    pub fn swt(dwt: &Dwt<V::Element>, levels: usize) -> Self {
        Self::build(dwt, levels, false)
    }

    /// A streaming [`Dwt::modwt_forward`] of `levels` levels.
    ///
    /// # Panics
    ///
    /// If `levels` is 0 or above 24.
    // RULE ZERO: construction only. Forwards to `build`.
    pub fn modwt(dwt: &Dwt<V::Element>, levels: usize) -> Self {
        Self::build(dwt, levels, true)
    }

    // RULE ZERO: construction only. Allocates zeroed level histories.
    fn build(dwt: &Dwt<V::Element>, levels: usize, modwt: bool) -> Self {
        assert!((1..=24).contains(&levels), "levels must be in 1..=24");
        let levels = (0..levels)
            .map(|j| {
                let dil = 1usize << j;
                let (s, d, _) = level_ranges(dwt, dil);
                let (look, hist) = look(hull(s, d));
                AnalysisLevel { hist: vec![V::ZERO; hist], dil, look }
            })
            .collect();
        Self { dwt: dwt.clone(), scales: dwt.stationary_scales(modwt), levels, x: Vec::new(), d: Vec::new(), cur: Vec::new() }
    }

    /// The number of levels.
    #[inline(always)]
    #[thermite::no_panic]
    pub fn levels(&self) -> usize {
        self.levels.len()
    }

    /// The delay in samples of detail band `level` (from 1). `delay(levels)` is also the
    /// approximation's.
    ///
    /// # Panics
    ///
    /// If `level` is 0 or above [`levels`](Self::levels).
    #[inline(always)]
    pub fn delay(&self, level: usize) -> usize {
        assert!((1..=self.levels.len()).contains(&level), "levels count from 1");
        self.levels[..level].iter().map(|l| l.look).sum()
    }

    /// Feeds `x` and appends `x.len()` coefficients to every band of `out`.
    ///
    /// # Panics
    ///
    /// If `out` does not have [`levels`](Self::levels) detail bands.
    // RULE ZERO: buffer management around the dispatched SWT level kernels, no `V`
    // arithmetic.
    pub fn process(&mut self, x: &[V], out: &mut Subbands<V>) {
        let nl = self.levels.len();
        assert_eq!(out.details.len(), nl, "the subbands must have one detail band per level");
        let b = x.len();
        if b == 0 {
            return;
        }
        let [ks, kd, _, _] = self.scales;
        let mut cur = core::mem::take(&mut self.cur);
        cur.clear();
        cur.extend_from_slice(x);
        for (lv, d_out) in self.levels.iter_mut().zip(out.details.iter_mut()) {
            let h = lv.hist.len();
            let w = h + b;
            self.x.clear();
            self.x.extend_from_slice(&lv.hist);
            self.x.extend_from_slice(&cur);
            self.d.clear();
            self.d.resize(w, V::ZERO);
            // Keep the last h inputs for the next call.
            let keep = &self.x[w - h..];
            lv.hist.copy_from_slice(keep);
            self.dwt.swt_level_forward(&mut self.x, &mut self.d, lv.dil % w, ks, kd);
            // Output k of this call sits at window index (h - look) + k.
            let o = h - lv.look;
            d_out.extend_from_slice(&self.d[o..o + b]);
            cur.clear();
            cur.extend_from_slice(&self.x[o..o + b]);
        }
        out.approx.extend_from_slice(&cur);
        self.cur = cur;
    }

    /// Forgets the stream (zero state).
    #[inline(always)]
    #[thermite::no_panic]
    pub fn reset(&mut self) {
        for lv in &mut self.levels {
            lv.hist.fill(V::ZERO);
        }
    }
}

#[derive(Debug, Clone)]
struct SynthesisLevel<V> {
    hs: Vec<V>,
    hd: Vec<V>,
    /// Extra delay of this level's detail band, to meet the approximation.
    fifo: Vec<V>,
    dil: usize,
    look: usize,
}

/// Streaming inverse of [`SwtAnalyzer`], causal and fixed-rate, lanes = channels: every call
/// takes `b` coefficients per band and appends `b` samples. Fed an analyzer's bands (same
/// plan, kind and levels), output `k` is the input sample `k - latency()` (zero before the
/// stream), up to rounding: each level is the inverse of [`Dwt::swt_inverse`] /
/// [`Dwt::modwt_inverse`], bit for bit on the zero-padded signal where it does not wrap.
#[derive(Debug, Clone)]
pub struct SwtSynthesizer<V: FloatVector> {
    dwt: Dwt<V::Element>,
    scales: [V::Element; 4],
    levels: Vec<SynthesisLevel<V>>,
    latency: usize,
    x: Vec<V>,
    d: Vec<V>,
    cur: Vec<V>,
}

impl<V: FloatVector> SwtSynthesizer<V> {
    /// The inverse of [`SwtAnalyzer::swt`].
    ///
    /// # Panics
    ///
    /// If `levels` is 0 or above 24.
    // RULE ZERO: construction only. Forwards to `build`.
    pub fn swt(dwt: &Dwt<V::Element>, levels: usize) -> Self {
        Self::build(dwt, levels, false)
    }

    /// The inverse of [`SwtAnalyzer::modwt`].
    ///
    /// # Panics
    ///
    /// If `levels` is 0 or above 24.
    // RULE ZERO: construction only. Forwards to `build`.
    pub fn modwt(dwt: &Dwt<V::Element>, levels: usize) -> Self {
        Self::build(dwt, levels, true)
    }

    // RULE ZERO: construction only. Allocates zeroed level histories.
    fn build(dwt: &Dwt<V::Element>, levels: usize, modwt: bool) -> Self {
        assert!((1..=24).contains(&levels), "levels must be in 1..=24");
        let ranges: Vec<_> = (0..levels).map(|j| level_ranges(dwt, 1usize << j)).collect();
        // Analysis delays: band j (from 0) arrives delayed by delta[j].
        let mut delta = Vec::with_capacity(levels);
        let mut acc = 0;
        for &(s, d, _) in &ranges {
            acc += look(hull(s, d)).0;
            delta.push(acc);
        }
        // Synthesis from the top: the approximation into level j is delayed by `sdelay`.
        let mut sdelay = delta[levels - 1];
        let mut out: Vec<SynthesisLevel<V>> = Vec::with_capacity(levels);
        for j in (0..levels).rev() {
            let (look, hist) = look(ranges[j].2);
            out.push(SynthesisLevel {
                hs: vec![V::ZERO; hist],
                hd: vec![V::ZERO; hist],
                fifo: vec![V::ZERO; sdelay - delta[j]],
                dil: 1usize << j,
                look,
            });
            sdelay += look;
        }
        out.reverse();
        Self {
            dwt: dwt.clone(),
            scales: dwt.stationary_scales(modwt),
            levels: out,
            latency: sdelay,
            x: Vec::new(),
            d: Vec::new(),
            cur: Vec::new(),
        }
    }

    /// The number of levels.
    #[inline(always)]
    #[thermite::no_panic]
    pub fn levels(&self) -> usize {
        self.levels.len()
    }

    /// The delay in samples from an analyzer's input to this synthesizer's output.
    #[inline(always)]
    #[thermite::no_panic]
    pub fn latency(&self) -> usize {
        self.latency
    }

    /// Feeds `b` coefficients of every band (all bands equally long) and appends `b`
    /// samples to `out`.
    ///
    /// # Panics
    ///
    /// If `bands` does not have [`levels`](Self::levels) detail bands, or the bands differ
    /// in length.
    // RULE ZERO: buffer management around the dispatched SWT level kernels, no `V`
    // arithmetic.
    pub fn process(&mut self, bands: &Subbands<V>, out: &mut Vec<V>) {
        let nl = self.levels.len();
        assert_eq!(bands.details.len(), nl, "the subbands must have one detail band per level");
        let b = bands.approx.len();
        assert!(bands.details.iter().all(|d| d.len() == b), "every band must have the same length");
        if b == 0 {
            return;
        }
        let [_, _, iks, ikd] = self.scales;
        let mut cur = core::mem::take(&mut self.cur);
        cur.clear();
        cur.extend_from_slice(&bands.approx);
        for (lv, band) in self.levels.iter_mut().zip(&bands.details).rev() {
            let h = lv.hs.len();
            let w = h + b;
            // The detail through its delay line.
            let f = lv.fifo.len();
            lv.fifo.extend_from_slice(band);
            self.x.clear();
            self.x.extend_from_slice(&lv.hs);
            self.x.extend_from_slice(&cur);
            self.d.clear();
            self.d.extend_from_slice(&lv.hd);
            self.d.extend_from_slice(&lv.fifo[..b]);
            lv.fifo.drain(..b);
            debug_assert_eq!(lv.fifo.len(), f);
            lv.hs.copy_from_slice(&self.x[w - h..]);
            lv.hd.copy_from_slice(&self.d[w - h..]);
            self.dwt.swt_level_inverse(&mut self.x, &mut self.d, lv.dil % w, iks, ikd);
            let o = h - lv.look;
            cur.clear();
            cur.extend_from_slice(&self.x[o..o + b]);
        }
        out.extend_from_slice(&cur);
        self.cur = cur;
    }

    /// Forgets the stream (zero state).
    #[inline(always)]
    #[thermite::no_panic]
    pub fn reset(&mut self) {
        for lv in &mut self.levels {
            lv.hs.fill(V::ZERO);
            lv.hd.fill(V::ZERO);
            lv.fifo.fill(V::ZERO);
        }
    }
}
