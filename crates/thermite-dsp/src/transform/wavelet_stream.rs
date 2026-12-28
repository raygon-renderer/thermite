//! Streaming (block by block) lifting DWT analysis and synthesis.

use alloc::vec;
use alloc::vec::Vec;

use thermite::prelude::*;

use super::wavelet::{Border, Dwt, LiftingStep, StepKind};

/// The bands of a multi-level wavelet transform: `details[j - 1]` is level `j`'s detail
/// band and `approx` the last level's approximation. [`DwtAnalyzer`] appends to them and
/// [`DwtSynthesizer`] reads them.
#[derive(Debug, Clone, PartialEq)]
pub struct Subbands<V> {
    /// The detail bands, finest (level 1) first.
    pub details: Vec<Vec<V>>,
    /// The approximation band of the coarsest level.
    pub approx: Vec<V>,
}

impl<V> Subbands<V> {
    /// Empty bands for `levels` levels.
    pub fn new(levels: usize) -> Self {
        Self { details: (0..levels).map(|_| Vec::new()).collect(), approx: Vec::new() }
    }

    /// The number of levels.
    #[inline(always)]
    #[thermite::no_panic]
    pub fn levels(&self) -> usize {
        self.details.len()
    }

    /// Empties every band, keeping the allocations.
    #[thermite::no_panic]
    pub fn clear(&mut self) {
        for d in &mut self.details {
            d.clear();
        }
        self.approx.clear();
    }
}

/// How far, in samples of a level, a lifted value depends on its neighbours: the range
/// `lo..=hi` relative to an even (`s`) and an odd (`d`) position, the sum `total` over the
/// steps of the farthest tap, and near the start of the signal (where reads reflect about
/// position 0) the last position each of the first `start.len()` values depends on.
#[derive(Debug, Clone)]
struct Reach {
    s: (isize, isize),
    d: (isize, isize),
    total: isize,
    start: Vec<isize>,
}

/// The positions a step reads relative to the sample it changes: `s_{i+o}` from `d_i` is
/// `2o - 1`, `d_{i+o}` from `s_i` is `2o + 1`. A second tap is 2 further.
#[thermite::no_panic]
fn step_offsets<E: FloatElement>(st: &LiftingStep<E>) -> (isize, isize) {
    let first = match st.kind {
        StepKind::Predict => 2 * st.offset - 1,
        StepKind::Update => 2 * st.offset + 1,
    };
    (first, if st.coefs[1] != E::ZERO { first + 2 } else { first })
}

impl Reach {
    /// The dependency ranges of the steps applied in order (forward) or reversed
    /// (inverse). The reads are the same, only the order differs.
    fn new<E: FloatElement>(steps: &[LiftingStep<E>], reverse: bool) -> Self {
        let ordered = |k: usize| if reverse { &steps[steps.len() - 1 - k] } else { &steps[k] };
        let (mut s, mut d, mut total) = ((0, 0), (0, 0), 0);
        for k in 0..steps.len() {
            let st = ordered(k);
            let (first, last) = step_offsets(st);
            match st.kind {
                StepKind::Predict => d = (d.0.min(s.0 + first), d.1.max(s.1 + last)),
                StepKind::Update => s = (s.0.min(d.0 + first), s.1.max(d.1 + last)),
            }
            total += first.abs().max(last.abs());
        }
        // Past `total` no chain of reads reaches below position 0. Simulate a margin of
        // `total + 2` beyond the table so its last entries see every read they make.
        let k = 2 * total as usize + 4;
        let k2 = k + total as usize + 2;
        let mut dep: Vec<isize> = (0..k2 as isize).collect();
        for j in 0..steps.len() {
            let st = ordered(j);
            let (first, last) = step_offsets(st);
            let parity = if st.kind == StepKind::Predict { 1 } else { 0 };
            for t in (parity..k2).step_by(2) {
                for off in [first, last] {
                    // Whole-sample reflection about 0. Reads past the margin are interior.
                    let r = (t as isize + off).unsigned_abs();
                    let far = if r < k2 { dep[r] } else { r as isize };
                    dep[t] = dep[t].max(far);
                }
            }
        }
        dep.truncate(k);
        Reach { s, d, total, start: dep }
    }

    /// Analysis pairs `(s_i, d_i)` final after `m` samples of a level: a prefix of pairs
    /// whose values depend on no position past `m - 1`.
    #[thermite::no_panic]
    fn analysis_pairs(&self, m: usize) -> usize {
        let last = m as isize - 1;
        let mut i = 0;
        while 2 * i + 1 < self.start.len() {
            if self.start[2 * i].max(self.start[2 * i + 1]) > last {
                return i;
            }
            i += 1;
        }
        let a = (last - self.s.1).div_euclid(2);
        let b = (last - 1 - self.d.1).div_euclid(2);
        i.max((a.min(b) + 1).max(0) as usize)
    }

    /// Synthesis samples final given `q` coefficient pairs of a level (positions
    /// `0..2q`): a prefix of samples depending on no position past `2q - 1`.
    #[thermite::no_panic]
    fn synthesis_samples(&self, q: usize) -> usize {
        let last = 2 * q as isize - 1;
        if let Some(p) = self.start.iter().position(|&e| e > last) {
            return p;
        }
        // Past the table the ranges hold. Find the first failure of each parity at or
        // after it.
        let k = self.start.len() as isize;
        let first_above = |t: isize, parity: isize| t + (t - parity).rem_euclid(2);
        let even = first_above(last - self.s.1 + 1, 0).max(k);
        let odd = first_above(last - self.d.1 + 1, 1).max(k + 1);
        even.min(odd) as usize
    }
}

/// The even window start keeping `next` (the first position still to emit) computable at
/// the end of the stream, and at least two of the `m` positions seen.
#[thermite::no_panic]
fn window_start(next: usize, total: isize, m: usize) -> usize {
    let ws = (next as isize - total).min(m as isize - 2).max(0) as usize;
    ws & !1
}

/// One analysis level's history: the samples from position `base` (even) on.
#[derive(Debug, Clone)]
struct AnalysisLevel<V> {
    buf: Vec<V>,
    base: usize,
    m: usize,
    done: usize,
}

/// Streaming DWT analysis: [`Dwt::forward`] with [`Border::Symmetric`] computed block by
/// block, lanes = channels, for arbitrary block lengths.
///
/// [`process`](Self::process) appends to each band of a [`Subbands`] the coefficients that
/// no later sample can change, and [`finish`](Self::finish) ends the stream: the
/// concatenated bands then equal the Mallat bands of [`Dwt::forward`] with
/// [`Border::Symmetric`] on the concatenated input, bit for bit (whatever the plan's own
/// border: a stream can only be extended symmetrically). Each level keeps a short history
/// and recomputes it with the new samples (line-based lifting, C. Chrysafis and A. Ortega,
/// "Line-based, reduced memory, wavelet image compression", IEEE Trans. Image Processing
/// 9(3), 2000). Emission depends only on the total sample count, not on how it was split
/// into blocks. [`stream_latency`] bounds the delay of an analysis-synthesis chain.
#[derive(Debug, Clone)]
pub struct DwtAnalyzer<V: FloatVector> {
    dwt: Dwt<V::Element>,
    reach: Reach,
    levels: Vec<AnalysisLevel<V>>,
    work: Vec<V>,
    scratch: Vec<V>,
    cur: Vec<V>,
    nxt: Vec<V>,
}

impl<V: FloatVector> DwtAnalyzer<V> {
    /// An analyzer of `levels` levels of `dwt` (its border is replaced by
    /// [`Border::Symmetric`]).
    ///
    /// # Panics
    ///
    /// If `levels` is 0.
    // RULE ZERO: construction only, empty buffers.
    pub fn new(dwt: &Dwt<V::Element>, levels: usize) -> Self {
        assert!(levels >= 1, "at least one level");
        let level = AnalysisLevel { buf: Vec::new(), base: 0, m: 0, done: 0 };
        Self {
            dwt: dwt.with_border(Border::Symmetric),
            reach: Reach::new(dwt.steps(), false),
            levels: vec![level; levels],
            work: Vec::new(),
            scratch: Vec::new(),
            cur: Vec::new(),
            nxt: Vec::new(),
        }
    }

    /// The number of levels.
    #[inline(always)]
    #[thermite::no_panic]
    pub fn levels(&self) -> usize {
        self.levels.len()
    }

    /// Feeds the next samples of the stream and appends the coefficients now final to
    /// `out`.
    ///
    /// # Panics
    ///
    /// If `out` does not have [`levels`](Self::levels) detail bands.
    // RULE ZERO: forwards to `run`, no `V` arithmetic.
    pub fn process(&mut self, x: &[V], out: &mut Subbands<V>) {
        self.run(x, out, false);
    }

    /// Ends the stream: appends the remaining coefficients (with the symmetric border at
    /// the end) to `out`, and resets the analyzer for a new stream. An empty stream gives
    /// nothing.
    ///
    /// # Panics
    ///
    /// If `out` does not have [`levels`](Self::levels) detail bands, or the stream is too
    /// short for the levels (as [`Dwt::forward`]: every level needs at least 2 samples).
    // RULE ZERO: forwards to `run`, no `V` arithmetic.
    pub fn finish(&mut self, out: &mut Subbands<V>) {
        self.run(&[], out, true);
        self.reset();
    }

    /// Forgets the stream.
    #[inline(always)]
    #[thermite::no_panic]
    pub fn reset(&mut self) {
        for lv in &mut self.levels {
            lv.buf.clear();
            lv.base = 0;
            lv.m = 0;
            lv.done = 0;
        }
    }

    // RULE ZERO: level loop over buffers. The transforms are the dispatched `Dwt`
    // kernels.
    fn run(&mut self, x: &[V], out: &mut Subbands<V>, fin: bool) {
        let nl = self.levels.len();
        assert_eq!(out.details.len(), nl, "the subbands must have one detail band per level");
        let Subbands { details, approx } = out;
        let mut cur = core::mem::take(&mut self.cur);
        let mut nxt = core::mem::take(&mut self.nxt);
        cur.clear();
        cur.extend_from_slice(x);
        for (j, (lv, d_out)) in self.levels.iter_mut().zip(details.iter_mut()).enumerate() {
            nxt.clear();
            let s_out = if j + 1 == nl { &mut *approx } else { &mut nxt };
            analysis_level(&self.dwt, &self.reach, lv, &mut self.work, &mut self.scratch, &cur, fin, s_out, d_out);
            core::mem::swap(&mut cur, &mut nxt);
        }
        self.cur = cur;
        self.nxt = nxt;
    }
}

#[allow(clippy::too_many_arguments)]
// RULE ZERO: buffer management around `Dwt::forward_with_scratch` (dispatched
// kernels), no `V` arithmetic.
fn analysis_level<V: FloatVector>(
    dwt: &Dwt<V::Element>,
    reach: &Reach,
    lv: &mut AnalysisLevel<V>,
    work: &mut Vec<V>,
    scratch: &mut Vec<V>,
    input: &[V],
    fin: bool,
    s_out: &mut Vec<V>,
    d_out: &mut Vec<V>,
) {
    lv.buf.extend_from_slice(input);
    lv.m += input.len();
    let m = lv.m;
    let (s_end, d_end) = if fin {
        if m == 0 {
            return;
        }
        assert!(m >= 2, "the stream is too short for this many levels");
        (m.div_ceil(2), m / 2)
    } else {
        let p = reach.analysis_pairs(m);
        (p, p)
    };
    if s_end > lv.done {
        let w = lv.buf.len();
        work.clear();
        work.extend_from_slice(&lv.buf);
        scratch.resize(w / 2, V::ZERO);
        dwt.forward_with_scratch(work, 1, scratch);
        let (b, ns) = (lv.base / 2, w.div_ceil(2));
        s_out.extend_from_slice(&work[lv.done - b..s_end - b]);
        d_out.extend_from_slice(&work[ns + lv.done - b..ns + d_end - b]);
        lv.done = s_end;
    }
    if !fin {
        let ws = window_start(2 * lv.done, reach.total, m);
        if ws > lv.base {
            lv.buf.drain(..ws - lv.base);
            lv.base = ws;
        }
    }
}

/// One synthesis level's history: coefficient pairs from `base` on.
#[derive(Debug, Clone)]
struct SynthesisLevel<V> {
    s: Vec<V>,
    d: Vec<V>,
    base: usize,
    ns: usize,
    nd: usize,
    done: usize,
}

/// Streaming DWT synthesis: [`Dwt::inverse`] with [`Border::Symmetric`] computed block by
/// block, lanes = channels, from bands that arrive in pieces (as [`DwtAnalyzer`] emits
/// them).
///
/// [`process`](Self::process) appends to the output the samples that no later coefficient
/// can change, and [`finish`](Self::finish) ends the stream. The concatenated output then
/// equals [`Dwt::inverse`] with [`Border::Symmetric`] of the concatenated bands, bit for
/// bit. Fed an analyzer's output, it reconstructs the input, delayed by at most
/// [`stream_latency`] samples until [`finish`](Self::finish).
#[derive(Debug, Clone)]
pub struct DwtSynthesizer<V: FloatVector> {
    dwt: Dwt<V::Element>,
    reach: Reach,
    levels: Vec<SynthesisLevel<V>>,
    work: Vec<V>,
    scratch: Vec<V>,
    cur: Vec<V>,
    nxt: Vec<V>,
}

impl<V: FloatVector> DwtSynthesizer<V> {
    /// A synthesizer of `levels` levels of `dwt` (its border is replaced by
    /// [`Border::Symmetric`]).
    ///
    /// # Panics
    ///
    /// If `levels` is 0.
    // RULE ZERO: construction only, empty buffers.
    pub fn new(dwt: &Dwt<V::Element>, levels: usize) -> Self {
        assert!(levels >= 1, "at least one level");
        let level = SynthesisLevel { s: Vec::new(), d: Vec::new(), base: 0, ns: 0, nd: 0, done: 0 };
        Self {
            dwt: dwt.with_border(Border::Symmetric),
            reach: Reach::new(dwt.steps(), true),
            levels: vec![level; levels],
            work: Vec::new(),
            scratch: Vec::new(),
            cur: Vec::new(),
            nxt: Vec::new(),
        }
    }

    /// The number of levels.
    #[inline(always)]
    #[thermite::no_panic]
    pub fn levels(&self) -> usize {
        self.levels.len()
    }

    /// Feeds the next coefficients of every band and appends the samples now final to
    /// `out`.
    ///
    /// # Panics
    ///
    /// If `bands` does not have [`levels`](Self::levels) detail bands.
    // RULE ZERO: forwards to `run`, no `V` arithmetic.
    pub fn process(&mut self, bands: &Subbands<V>, out: &mut Vec<V>) {
        self.run(bands, out, false);
    }

    /// Ends the stream after the last [`process`](Self::process): appends the remaining
    /// samples to `out` and resets the synthesizer.
    ///
    /// # Panics
    ///
    /// If the band lengths received do not fit one signal length (at every level the
    /// approximation has as many coefficients as the detail, or one more), or a level has a
    /// single coefficient.
    // RULE ZERO: forwards to `run`, no `V` arithmetic.
    pub fn finish(&mut self, out: &mut Vec<V>) {
        let empty = Subbands::new(self.levels.len());
        self.run(&empty, out, true);
        self.reset();
    }

    /// Forgets the stream.
    #[inline(always)]
    #[thermite::no_panic]
    pub fn reset(&mut self) {
        for lv in &mut self.levels {
            lv.s.clear();
            lv.d.clear();
            lv.base = 0;
            lv.ns = 0;
            lv.nd = 0;
            lv.done = 0;
        }
    }

    // RULE ZERO: level loop over buffers. The transforms are the dispatched `Dwt`
    // kernels.
    fn run(&mut self, bands: &Subbands<V>, out: &mut Vec<V>, fin: bool) {
        let nl = self.levels.len();
        assert_eq!(bands.details.len(), nl, "the subbands must have one detail band per level");
        let mut cur = core::mem::take(&mut self.cur);
        let mut nxt = core::mem::take(&mut self.nxt);
        cur.clear();
        cur.extend_from_slice(&bands.approx);
        for j in (0..nl).rev() {
            nxt.clear();
            let x_out = if j == 0 { &mut *out } else { &mut nxt };
            let lv = &mut self.levels[j];
            synthesis_level(&self.dwt, &self.reach, lv, &mut self.work, &mut self.scratch, &cur, &bands.details[j], fin, x_out);
            core::mem::swap(&mut cur, &mut nxt);
        }
        self.cur = cur;
        self.nxt = nxt;
    }
}

#[allow(clippy::too_many_arguments)]
// RULE ZERO: buffer management around `Dwt::inverse_with_scratch` (dispatched
// kernels), no `V` arithmetic.
fn synthesis_level<V: FloatVector>(
    dwt: &Dwt<V::Element>,
    reach: &Reach,
    lv: &mut SynthesisLevel<V>,
    work: &mut Vec<V>,
    scratch: &mut Vec<V>,
    s_in: &[V],
    d_in: &[V],
    fin: bool,
    x_out: &mut Vec<V>,
) {
    lv.s.extend_from_slice(s_in);
    lv.d.extend_from_slice(d_in);
    lv.ns += s_in.len();
    lv.nd += d_in.len();
    let q = lv.ns.min(lv.nd);
    let (end, ks, kd) = if fin {
        let m = lv.ns + lv.nd;
        if m == 0 {
            return;
        }
        assert!(lv.ns == lv.nd || lv.ns == lv.nd + 1, "approximation and detail lengths do not fit one signal");
        assert!(m >= 2, "a level needs at least 2 coefficients");
        (m, lv.ns - lv.base, lv.nd - lv.base)
    } else {
        (reach.synthesis_samples(q), q - lv.base, q - lv.base)
    };
    if end > lv.done {
        work.clear();
        work.extend_from_slice(&lv.s[..ks]);
        work.extend_from_slice(&lv.d[..kd]);
        scratch.resize(work.len() / 2, V::ZERO);
        dwt.inverse_with_scratch(work, 1, scratch);
        let p0 = 2 * lv.base;
        x_out.extend_from_slice(&work[lv.done - p0..end - p0]);
        lv.done = end;
    }
    if !fin {
        let ws = window_start(lv.done, reach.total, 2 * q);
        let b = ws / 2;
        if b > lv.base {
            lv.s.drain(..b - lv.base);
            lv.d.drain(..b - lv.base);
            lv.base = b;
        }
    }
}

/// The most samples a [`DwtSynthesizer`] fed by a [`DwtAnalyzer`] (same plan and levels,
/// one call each per block) trails the input before [`DwtAnalyzer::finish`]: after `N`
/// input samples, at least `N - stream_latency` reconstructed samples are out, and the
/// bound is reached. Counts only (no arithmetic on samples), costing
/// `$O((S + 4) \, 2^{J} J)$` for `J` levels and a few-sample lifting reach `S`.
///
/// # Panics
///
/// If `levels` is 0 or above 24 (the count runs over `$2^J$` input lengths).
pub fn stream_latency<E: FloatElement>(dwt: &Dwt<E>, levels: usize) -> usize {
    assert!((1..=24).contains(&levels), "levels must be in 1..=24");
    let ra = Reach::new(dwt.steps(), false);
    let rs = Reach::new(dwt.steps(), true);
    let total = ra.total.max(rs.total) as usize;
    // Past n0 every count is in its linear regime and the delay has period 2^J.
    let n0 = (1usize << (levels + 2)) * (total + 4);
    let mut pairs = vec![0usize; levels];
    let mut worst = 0;
    for n in 0..n0 + (1usize << levels) {
        let mut m = n;
        for p in pairs.iter_mut() {
            *p = ra.analysis_pairs(m);
            m = *p;
        }
        let mut s = m;
        for &p in pairs.iter().rev() {
            s = rs.synthesis_samples(s.min(p));
        }
        worst = worst.max(n - s);
    }
    worst
}
