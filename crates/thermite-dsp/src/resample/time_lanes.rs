//! Polyphase FIR decimation and interpolation of one stream with time in lanes: the lanes
//! of a vector are consecutive outputs of the same signal, so a single channel still
//! fills the register. [`decimate_stream`](super::decimate_stream) and
//! [`interpolate_stream`] process a whole signal, and [`StreamDecimator`] and
//! [`StreamInterpolator`] are their block-by-block forms.
//!
//! Interpolation by `L` reads the input held `L` times, `$r_s = x_{\lfloor s / L
//! \rfloor}$`: output `t` is `$y_t = \sum_q h_{(t \bmod L) + qL}\, r_{t - qL}$`, so a vector of
//! outputs `$t_0 .. t_0 + W$` is `$\sum_q T_q \odot r[t_0 - qL .. t_0 - qL + W]$` with the
//! per-lane taps `$T_q$` set by `$t_0 \bmod L$`, one of `$L / \gcd(W, L)$` patterns. Each
//! output vector costs `$\lceil K / L \rceil$` multiply-adds for `K` taps, the polyphase
//! count, with no zero of the stuffed signal ever multiplied.

use core::marker::PhantomData;

use alloc::vec;
use alloc::vec::Vec;

use thermite::prelude::*;

use super::polyphase::{carry_tail, decimate_stream_kernel, phase_taps, split_phases};

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

#[inline(always)]
#[thermite::no_panic]
fn zero<V: FloatVector>() -> V::Element {
    <V::Element as FloatElement>::from_int(0)
}

/// The per-lane tap table of an interpolator by `l` with `w` lanes: pattern `c`, tap `q`,
/// lane `i` at `(c branch + q) w + i` holds `$h_{((c w + i) \bmod l) + q l}$` (zero past the
/// end). Returns the table, the branch length and the pattern count.
fn interp_table<E: Copy>(h: &[E], l: usize, w: usize, zero: E) -> (Vec<E>, usize, usize) {
    let branch = h.len().div_ceil(l);
    let patterns = l / gcd(w, l);
    let mut table = Vec::with_capacity(patterns * branch * w);
    for c in 0..patterns {
        for q in 0..branch {
            for i in 0..w {
                table.push(h.get((c * w + i) % l + q * l).copied().unwrap_or(zero));
            }
        }
    }
    (table, branch, patterns)
}

/// `head` then `tail`, held `l` times into `r`, cut or zero-extended to `len`.
fn hold<E: Copy>(head: &[E], tail: &[E], l: usize, len: usize, zero: E, r: &mut Vec<E>) {
    r.clear();
    r.resize(len, zero);
    for (c, &v) in r.chunks_mut(l).zip(head.iter().chain(tail)) {
        c.fill(v);
    }
}

/// Fills `y` (whole vectors): vector `b` is `$\sum_q T_q \odot r[pad + bW - ql ..]$`, the
/// taps from pattern `b mod patterns` of `table`.
#[thermite::dispatch(V, outline)]
fn interpolate_stream_kernel<V: FloatVector>(
    r: &[V::Element],
    pad: usize,
    table: &[V::Element],
    branch: usize,
    patterns: usize,
    l: usize,
    y: &mut [V::Element],
) {
    let w = V::LANES;
    let blocks = y.len() / w;
    // Checked, so the kernel is sound on its own: a wrapped size would pass short slices
    // to the unchecked loads.
    let lead = branch.saturating_sub(1).checked_mul(l);
    let reach = match blocks.checked_mul(w) {
        Some(e) => e.checked_add(pad),
        None => None,
    };
    let entries = match patterns.checked_mul(branch) {
        Some(e) => e.checked_mul(w),
        None => None,
    };
    assert!(
        matches!(lead, Some(e) if pad >= e)
            && matches!(reach, Some(e) if r.len() >= e)
            && matches!(entries, Some(e) if table.len() >= e)
    );
    let (rp, tp) = (r.as_ptr(), table.as_ptr());
    let quads = branch / 4;
    let mut c = 0;
    for (b, out) in y.chunks_exact_mut(w).enumerate() {
        let t0 = pad + b * w;
        let row = c * branch * w;
        let mut acc = [V::ZERO; 4];
        // SAFETY (every load below): q < branch, so t0 - q l >= pad - (branch - 1) l >= 0
        // and t0 - q l + w <= pad + blocks w <= r.len(), and row + (q + 1) w <= patterns
        // branch w <= table.len().
        for k in 0..quads {
            let q = 4 * k;
            unsafe {
                acc[0] = V::load(tp.add(row + q * w)).mul_adde(V::load(rp.add(t0 - q * l)), acc[0]);
                acc[1] = V::load(tp.add(row + (q + 1) * w)).mul_adde(V::load(rp.add(t0 - (q + 1) * l)), acc[1]);
                acc[2] = V::load(tp.add(row + (q + 2) * w)).mul_adde(V::load(rp.add(t0 - (q + 2) * l)), acc[2]);
                acc[3] = V::load(tp.add(row + (q + 3) * w)).mul_adde(V::load(rp.add(t0 - (q + 3) * l)), acc[3]);
            }
        }
        for q in 4 * quads..branch {
            unsafe {
                acc[0] = V::load(tp.add(row + q * w)).mul_adde(V::load(rp.add(t0 - q * l)), acc[0]);
            }
        }
        ((acc[0] + acc[1]) + (acc[2] + acc[3])).copy_to_slice(out);
        c = if c + 1 == patterns { 0 } else { c + 1 };
    }
}

/// One stream interpolated by `factor` with the FIR `h`, lanes = consecutive outputs:
/// `upfirdn(h, x, factor, 1)` (zero stuffing, the full convolution, `$(n - 1) L + K$`
/// samples for `n` inputs and `K` taps).
///
/// With the input held `L` times, `$r_s = x_{\lfloor s / L \rfloor}$`, output `t` is `$y_t =
/// \sum_q h_{(t \bmod L) + qL}\, r_{t - qL}$`, so a vector of `W` outputs from `$t_0$` is
/// `$\sum_q T_q \odot r[t_0 - qL .. t_0 - qL + W]$` with per-lane taps `$T_q$` set by `$t_0
/// \bmod L$` (one of `$L / \gcd(W, L)$` patterns): `$\lceil K / L \rceil$` multiply-adds per
/// output vector, and no stuffed zero is ever multiplied. The passband gain is that of `h`
/// over `L`: scale the taps by `L` for unit gain.
///
/// # Panics
///
/// If `h` or `x` is empty, `factor` is zero, or the output length overflows `usize`.
// RULE ZERO: scalar staging. The filtering is the dispatched
// `interpolate_stream_kernel`.
pub fn interpolate_stream<V: FloatVector>(h: &[V::Element], factor: usize, x: &[V::Element]) -> Vec<V::Element> {
    assert!(!h.is_empty() && !x.is_empty() && factor > 0, "need taps, a signal and a factor");
    let (l, w, z) = (factor, V::LANES, zero::<V>());
    let out_len = super::checked_len(x.len() - 1, l).checked_add(h.len()).expect("output length overflows usize");
    let (table, branch, patterns) = interp_table(h, l, w, z);
    let blocks = out_len.div_ceil(w);
    let pad = (branch - 1) * l;
    let mut r = Vec::new();
    hold(&vec![z; branch - 1], x, l, pad + blocks * w, z, &mut r);
    let mut y = vec![z; blocks * w];
    interpolate_stream_kernel::<V>(&r, pad, &table, branch, patterns, l, &mut y);
    y.truncate(out_len);
    y
}

/// Streaming decimation of one stream by an integer factor, lanes = consecutive outputs:
/// [`decimate_stream`](super::decimate_stream) cut into blocks of any length.
///
/// Outputs are `$y_k = \sum_j h_j x_{kM - j}$`, counting inputs from 0 since the last
/// [`reset`](Self::reset): the first input produces the first output, then every `M`-th
/// (as [`FirDecimator`](super::FirDecimator), which runs lanes = channels). Each call
/// splits the block and the last `K - 1` inputs into phase streams once, then computes
/// whole vectors of outputs. The last vector's spare lanes are computed and dropped.
#[derive(Debug, Clone)]
pub struct StreamDecimator<V: FloatVector> {
    /// Phase-major taps, `factor` branches of `branch`.
    taps: Vec<V::Element>,
    branch: usize,
    factor: usize,
    /// The last `K - 1` inputs, oldest first.
    hist: Vec<V::Element>,
    /// Inputs until the next output.
    wait: usize,
    phases: Vec<V::Element>,
    out: Vec<V::Element>,
    _v: PhantomData<V>,
}

#[thermite::no_panic_all]
impl<V: FloatVector> StreamDecimator<V> {
    /// A decimator by `factor` with taps `h`, at rest.
    ///
    /// # Panics
    ///
    /// If `h` is empty or `factor` is zero.
    // RULE ZERO: construction only (scalar tap tables, names `V` for its lane count).
    #[may_panic]
    pub fn new(h: &[V::Element], factor: usize) -> Self {
        assert!(!h.is_empty() && factor > 0, "need taps and a nonzero factor");
        let z = zero::<V>();
        Self {
            taps: phase_taps(h, factor, z),
            branch: h.len().div_ceil(factor),
            factor,
            hist: vec![z; h.len() - 1],
            wait: 0,
            phases: Vec::new(),
            out: Vec::new(),
            _v: PhantomData,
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

    /// Feeds `x` and writes the outputs it completes to the front of `y`, returning how
    /// many.
    ///
    /// # Panics
    ///
    /// If `y` is shorter than [`outputs_for`](Self::outputs_for)`(x.len())`.
    // RULE ZERO: scalar phase staging. The filtering is the dispatched
    // `decimate_stream_kernel`.
    #[may_panic]
    pub fn process(&mut self, x: &[V::Element], y: &mut [V::Element]) -> usize {
        let n_out = self.outputs_for(x.len());
        assert!(y.len() >= n_out, "output too short");
        let (m, w, z) = (self.factor, V::LANES, zero::<V>());
        let keep = self.hist.len();
        if n_out > 0 {
            let blocks = n_out.div_ceil(w);
            let pad = self.branch - 1;
            let plen = pad + blocks * w;
            split_phases(&self.hist, x, keep + self.wait, m, pad, plen, z, &mut self.phases);
            self.out.clear();
            self.out.resize(blocks * w, z);
            decimate_stream_kernel::<V>(&self.phases, plen, pad, &self.taps, self.branch, m, &mut self.out);
            y[..n_out].copy_from_slice(&self.out[..n_out]);
        }
        carry_tail(&mut self.hist, x);
        self.wait = self.wait + n_out * m - x.len();
        n_out
    }

    /// Clears the history, so the next input produces an output.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.hist.fill(zero::<V>());
        self.wait = 0;
    }
}

/// Streaming interpolation of one stream by an integer factor, lanes = consecutive
/// outputs: [`interpolate_stream`] cut into blocks of any length.
///
/// Each input `$x_n$` produces the `L` outputs `$y_{nL + p} = \sum_j h_{p + jL} x_{n - j}$`
/// (as [`FirInterpolator`](super::FirInterpolator), which runs lanes = channels). Each
/// call holds the block and the last `$\lceil K / L \rceil - 1$` inputs `L` times, then
/// computes whole vectors of outputs.
#[derive(Debug, Clone)]
pub struct StreamInterpolator<V: FloatVector> {
    table: Vec<V::Element>,
    branch: usize,
    patterns: usize,
    factor: usize,
    /// The last `branch - 1` inputs, oldest first.
    hist: Vec<V::Element>,
    held: Vec<V::Element>,
    out: Vec<V::Element>,
    _v: PhantomData<V>,
}

#[thermite::no_panic_all]
impl<V: FloatVector> StreamInterpolator<V> {
    /// An interpolator by `factor` with taps `h`, at rest.
    ///
    /// # Panics
    ///
    /// If `h` is empty or `factor` is zero.
    // RULE ZERO: construction only (scalar tap tables, names `V` for its lane count).
    #[may_panic]
    pub fn new(h: &[V::Element], factor: usize) -> Self {
        assert!(!h.is_empty() && factor > 0, "need taps and a nonzero factor");
        let z = zero::<V>();
        let (table, branch, patterns) = interp_table(h, factor, V::LANES, z);
        Self {
            table,
            branch,
            patterns,
            factor,
            hist: vec![z; branch - 1],
            held: Vec::new(),
            out: Vec::new(),
            _v: PhantomData,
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
    // RULE ZERO: scalar hold staging. The filtering is the dispatched
    // `interpolate_stream_kernel`.
    #[may_panic]
    pub fn process(&mut self, x: &[V::Element], y: &mut [V::Element]) {
        let (l, w, z) = (self.factor, V::LANES, zero::<V>());
        assert!(super::holds_product(y.len(), x.len(), l), "output too short");
        let n_out = x.len() * l;
        let keep = self.hist.len();
        if n_out > 0 {
            let blocks = n_out.div_ceil(w);
            let pad = keep * l;
            hold(&self.hist, x, l, pad + blocks * w, z, &mut self.held);
            self.out.clear();
            self.out.resize(blocks * w, z);
            interpolate_stream_kernel::<V>(&self.held, pad, &self.table, self.branch, self.patterns, l, &mut self.out);
            y[..n_out].copy_from_slice(&self.out[..n_out]);
        }
        carry_tail(&mut self.hist, x);
    }

    /// Clears the history.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.hist.fill(zero::<V>());
    }
}
