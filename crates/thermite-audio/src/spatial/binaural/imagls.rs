//! iMagLS: a joint refinement of the MagLS filters above the cutoff that adds an
//! interaural level difference (ILD) term to the magnitude fit (Berebi, Ben-Hur, Alon,
//! Rafaely, "iMagLS: Interaural level difference with magnitude least-squares loss for
//! optimized first-order head-related transfer function", Forum Acusticum 2023), with
//! the spectral-smoothness term of their binaural signal matching follow-up (Berebi et
//! al., "BSM-iMagLS", 2025) that keeps the ILD term from adding ripple.
//!
//! The loss is a sum of squared residuals `J = |r(x)|^2` over the filter coefficients
//! `x`: magnitude errors, their slope across bins, ILD errors per third octave, and a
//! Tikhonov term. Two solvers start from the MagLS solution:
//! - [`Solver::Lbfgs`]: limited-memory BFGS on the gradient `2 J_r^T r`.
//! - [`Solver::GaussNewton`]: each step solves `(J_r^T J_r + mu I) p = -J_r^T r` by
//!   conjugate gradients (a truncated, damped Gauss-Newton step), where `J_r v` comes
//!   from a forward pass in forward-mode [`Dual`] numbers and `J_r^T` from the
//!   hand-written adjoint.
//!
//! Vectors run across directions (lanes = directions, padded with zero-weight
//! directions to whole vectors): the decode is broadcast multiply-adds over the
//! transposed spherical harmonic matrix, the adjoint the matching accumulations. One
//! pass fuses the residuals and the adjoint bin by bin, so nothing of size bins x
//! directions is written: the ILD adjoint, which needs whole-band energies first,
//! decodes the bins a second time instead.

use alloc::vec;
use alloc::vec::Vec;
use core::ops::{Add, Div, Mul, Sub};

use thermite::math::{ScalarMath, TranscendentalMath};
use thermite::prelude::*;
use thermite_dual::{Dual, DualValue};

/// The iMagLS optimizer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Solver {
    /// Limited-memory BFGS (10 pairs) with a backtracking line search.
    Lbfgs,
    /// Damped Gauss-Newton steps solved by conjugate gradients on exact
    /// Jacobian-vector products ([`Dual`] forward passes).
    GaussNewton,
}

/// iMagLS settings ([`MagLs::imagls`](super::MagLs::imagls)).
#[derive(Debug, Clone, Copy)]
pub struct IMagLs {
    /// Weight of the ILD term against the magnitude term, both normalized to 1 at the
    /// MagLS solution (the papers balance them equally at the start).
    pub ild_weight: f64,
    /// Weight of the smoothness term (the magnitude error's slope across bins) relative
    /// to the magnitude term (0.4 in BSM-iMagLS).
    pub smoothness: f64,
    /// Outer iterations: L-BFGS iterations, or Gauss-Newton steps.
    pub iterations: usize,
    /// Conjugate gradient iterations per Gauss-Newton step.
    pub cg_iterations: usize,
    /// The optimizer.
    pub solver: Solver,
    /// ILD bands per octave above the cutoff (3: third octaves, 6: close to the ear's
    /// critical bandwidth above 1 kHz).
    pub bands_per_octave: f64,
}

impl IMagLs {
    /// Equal ILD and magnitude weights, smoothness 0.4, sixth-octave ILD bands, 100
    /// L-BFGS iterations.
    ///
    /// On SADIE II D1 at order 3 after [`MagLs::new`](super::MagLs::new)'s design (1586
    /// directions, 512 taps, errors as mean third-octave level / third-octave ILD /
    /// sixth-octave ILD): 0.97 / 1.15 / 1.28 dB -> 0.95 / 0.97 / 1.04 dB. Third-octave
    /// ILD bands reach 0.96 / 0.99 / 1.15. With [`MagLs::bilateral`](super::MagLs::bilateral):
    /// 0.92 / 0.96 / 1.02 dB at the bilateral design's interaural time difference
    /// (30 us around the horizon).
    ///
    /// Other settings measured there: 300 iterations reach 0.92 / 0.93 / 1.00 dB but let
    /// the phases between 1.5 and 3 kHz drift (bilateral ITD 30 -> 42 us). Cutoffs of 1,
    /// 2 and 2.5 kHz are all worse than 1.5. An ILD weight of 3 trades level for ILD.
    /// [`Solver::GaussNewton`] reaches less per unit of time.
    #[inline(always)]
    pub fn new() -> Self {
        Self {
            ild_weight: 1.0,
            smoothness: 0.4,
            iterations: 100,
            cg_iterations: 20,
            solver: Solver::Lbfgs,
            bands_per_octave: 6.0,
        }
    }
}

impl Default for IMagLs {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

/// The fit above the cutoff: SH matrix `y` (`[direction][channel]`), HRIR spectra
/// `hre`, `him` (`[ear][direction][bin]`), bins `k0..bins`, area weights, third-octave
/// ILD bands `(first bin, end bin)`.
pub(super) struct Problem<'a> {
    pub y: &'a [f64],
    pub n: usize,
    pub hre: &'a [f64],
    pub him: &'a [f64],
    pub bins: usize,
    pub k0: usize,
    pub weights: &'a [f64],
    pub bands: &'a [(usize, usize)],
    pub regularization: f64,
}

/// A lane value of the forward pass: `V` for values, `Dual<V, 1>` for values plus one
/// directional derivative.
trait Lane<V>:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Add<V, Output = Self>
    + Sub<V, Output = Self>
    + Mul<V, Output = Self>
{
    /// Whether the adjoint is fed derivatives (`J v`) rather than values.
    const TANGENT: bool;
    /// Direction blocks decoded together: enough independent multiply-add chains (two
    /// per block, four for duals) to cover the latency without spilling.
    const GROUP: usize;
    /// The input coefficient `x` with tangent `v`, splatted.
    fn input(x: f64, v: f64) -> Self;
    fn constant(v: V) -> Self;
    /// `self * y + acc`, fused where the backend has it.
    fn mul_acc(self, y: V, acc: Self) -> Self;
    fn sqrt(self) -> Self;
    fn ln(self) -> Self;
    /// The values, or the tangents when [`TANGENT`](Self::TANGENT).
    fn out(self) -> V;
    fn value(self) -> V;
}

impl<V: TranscendentalMath<Element = f64>> Lane<V> for V {
    const TANGENT: bool = false;
    const GROUP: usize = 4;
    #[inline(always)]
    fn input(x: f64, _: f64) -> Self {
        V::splat(x)
    }
    #[inline(always)]
    fn constant(v: V) -> Self {
        v
    }
    #[inline(always)]
    fn mul_acc(self, y: V, acc: Self) -> Self {
        self.mul_adde(y, acc)
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        FloatVector::sqrt(self)
    }
    #[inline(always)]
    fn ln(self) -> Self {
        TranscendentalMath::ln(self)
    }
    #[inline(always)]
    fn out(self) -> V {
        self
    }
    #[inline(always)]
    fn value(self) -> V {
        self
    }
}

impl<V: TranscendentalMath<Element = f64> + DualValue> Lane<V> for Dual<V, 1> {
    const TANGENT: bool = true;
    const GROUP: usize = 2;
    #[inline(always)]
    fn input(x: f64, v: f64) -> Self {
        Dual::new(V::splat(x), [V::splat(v)])
    }
    #[inline(always)]
    fn constant(v: V) -> Self {
        Dual::constant(v)
    }
    #[inline(always)]
    fn mul_acc(self, y: V, acc: Self) -> Self {
        Dual::new(self.re.mul_adde(y, acc.re), [self.dual[0].mul_adde(y, acc.dual[0])])
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        let s = FloatVector::sqrt(self.re);
        self.chain(s, V::HALF / s)
    }
    #[inline(always)]
    fn ln(self) -> Self {
        self.chain(TranscendentalMath::ln(self.re), V::ONE / self.re)
    }
    #[inline(always)]
    fn out(self) -> V {
        self.dual[0]
    }
    #[inline(always)]
    fn value(self) -> V {
        self.re
    }
}

/// Sums from one pass: squared residual values of the magnitude part (magnitude,
/// smoothness, Tikhonov) and of the ILD part, and for a dual pass also `|J v|^2` and `r . J
/// v`.
#[derive(Debug, Clone, Copy, Default)]
#[cfg_attr(not(test), allow(dead_code))] // `tan2` and `cross` are the tests' consistency checks
struct Sums {
    mag: f64,
    ild: f64,
    tan2: f64,
    cross: f64,
}

/// Running vector sums behind [`Sums`].
struct Tally<V> {
    val: V,
    tan2: V,
    cross: V,
}

impl<V: FloatVector<Element = f64>> Tally<V> {
    #[inline(always)]
    fn new() -> Self {
        Self {
            val: V::ZERO,
            tan2: V::ZERO,
            cross: V::ZERO,
        }
    }

    #[inline(always)]
    fn add<T: Lane<V>>(&mut self, r: T) {
        let (v, t) = (r.value(), r.out());
        self.val = v.mul_adde(v, self.val);
        if T::TANGENT {
            self.tan2 = t.mul_adde(t, self.tan2);
            self.cross = v.mul_adde(t, self.cross);
        }
    }
}

/// One vector from `s[i..]`.
#[inline(always)]
fn load<V: FloatVector<Element = f64>>(s: &[f64], i: usize) -> V {
    V::from_slice(&s[i..][..V::LANES])
}

/// Adds one bin's adjoint into `out` (`[2 n]`, real and imaginary per channel): per
/// channel `c`, `sum_d y[c][d] (cr[d], ci[d])` over the direction blocks, with two
/// accumulator pairs in registers.
#[inline(always)]
fn reduce<V: FloatVector<Element = f64>>(yt: &[f64], dp: usize, cr: &[V], ci: &[V], out: &mut [f64]) {
    let l = V::LANES;
    // Block counts are whole groups of four: eight independent chains, no remainder.
    for (row, o) in yt.chunks_exact(dp).zip(out.as_chunks_mut::<2>().0) {
        let (mut r, mut i) = ([V::ZERO; 4], [V::ZERO; 4]);
        for (y, (cr4, ci4)) in row.chunks_exact(4 * l).zip(cr.as_chunks::<4>().0.iter().zip(ci.as_chunks::<4>().0)) {
            for g in 0..4 {
                let yg = V::from_slice(&y[g * l..][..l]);
                r[g] = yg.mul_adde(cr4[g], r[g]);
                i[g] = yg.mul_adde(ci4[g], i[g]);
            }
        }
        o[0] += ((r[0] + r[1]) + (r[2] + r[3])).sum_elements();
        o[1] += ((i[0] + i[1]) + (i[2] + i[3])).sum_elements();
    }
}

const DB: f64 = 10.0 / core::f64::consts::LN_10;

/// The objective's fixed data, directions padded to `dp` (a multiple of `V::LANES`).
struct Objective<V> {
    n: usize,
    dp: usize,
    kn: usize,
    b_n: usize,
    /// SH matrix transposed, `[channel][direction]` (adjoint reductions, Gram
    /// matrices).
    yt: Vec<f64>,
    /// SH matrix in groups of four direction blocks, `[group][channel][block][lane]` (the
    /// decode: one group's blocks for each channel contiguous).
    yb: Vec<f64>,
    weights: Vec<f64>,
    /// `sqrt` of the area weights, `[direction]`.
    sw: Vec<f64>,
    /// HRIR magnitudes `[ear][bin - k0][direction]`.
    mag: Vec<f64>,
    /// Per bin, `1 / sum_d w_d (|H_L|^2 + |H_R|^2)`.
    inv_mu: Vec<f64>,
    /// Reference ILD (dB) `[band][direction]`, and per-band energy floor.
    ild: Vec<f64>,
    floor: Vec<f64>,
    /// Band index of each fitted bin, or `usize::MAX`.
    band_of: Vec<usize>,
    rho: f64,
    s: IMagLs,
    /// Residual coefficients: magnitude `sw[d] sk[k]` (smoothness `sqrt(smoothness)`
    /// times it), ILD `ci[d]`, Tikhonov `ct[k]`.
    sk: Vec<f64>,
    ci: Vec<f64>,
    ct: Vec<f64>,
    _v: core::marker::PhantomData<V>,
}

impl<V: TranscendentalMath<Element = f64> + DualValue> Objective<V> {
    #[inline(always)]
    fn new(p: &Problem<'_>, s: IMagLs) -> Self {
        let (n, d_n, bins, k0) = (p.n, p.weights.len(), p.bins, p.k0);
        let l = V::LANES;
        // Whole groups of four blocks.
        let dp = d_n.div_ceil(4 * l) * 4 * l;
        let kn = bins - k0;
        let b_n = p.bands.len();
        let mut yt = vec![0.0; n * dp];
        let mut yb = vec![0.0; n * dp];
        for (d, row) in p.y.chunks_exact(n).enumerate() {
            for (c, &v) in row.iter().enumerate() {
                yt[c * dp + d] = v;
                let (grp, blk, lane) = (d / (4 * l), d / l % 4, d % l);
                yb[((grp * n + c) * 4 + blk) * l + lane] = v;
            }
        }
        let mut weights = vec![0.0; dp];
        weights[..d_n].copy_from_slice(p.weights);
        let sw = weights.iter().map(|w| w.scalar_sqrt()).collect();
        let mut mag = vec![0.0; 2 * kn * dp];
        let mut inv_mu = vec![0.0; kn];
        let mut ref_e = vec![0.0; 2 * b_n * dp];
        let mut band_of = vec![usize::MAX; kn];
        for (b, &(lo, hi)) in p.bands.iter().enumerate() {
            for k in lo.max(k0)..hi.min(bins) {
                band_of[k - k0] = b;
            }
        }
        for e in 0..2 {
            for d in 0..d_n {
                for k in k0..bins {
                    let at = (e * d_n + d) * bins + k;
                    let p2 = p.hre[at] * p.hre[at] + p.him[at] * p.him[at];
                    mag[(e * kn + k - k0) * dp + d] = p2.scalar_sqrt();
                    inv_mu[k - k0] += p.weights[d] * p2;
                    let b = band_of[k - k0];
                    if b != usize::MAX {
                        ref_e[(e * b_n + b) * dp + d] += p2;
                    }
                }
            }
        }
        for v in &mut inv_mu {
            *v = if *v > 0.0 { 1.0 / *v } else { 0.0 };
        }
        let mut floor = vec![0.0; b_n];
        for (b, f) in floor.iter_mut().enumerate() {
            let mean: f64 = (0..d_n)
                .map(|d| 0.5 * (ref_e[b * dp + d] + ref_e[(b_n + b) * dp + d]))
                .sum::<f64>()
                / d_n as f64;
            *f = 1e-6 * mean + 1e-300;
        }
        let mut ild = vec![0.0; b_n * dp];
        for b in 0..b_n {
            for d in 0..d_n {
                ild[b * dp + d] =
                    DB * ((ref_e[b * dp + d] + floor[b]) / (ref_e[(b_n + b) * dp + d] + floor[b])).scalar_ln();
            }
        }
        // Tikhonov weight matching the least squares fit's: `regularization` times the
        // mean diagonal of the weighted normal matrix.
        let mut diag = 0.0;
        for (row, &w) in p.y.chunks_exact(n).zip(p.weights) {
            for v in row {
                diag += w * v * v;
            }
        }
        let rho = p.regularization * diag / n as f64;
        let mut obj = Self {
            n,
            dp,
            kn,
            b_n,
            yt,
            yb,
            weights,
            sw,
            mag,
            inv_mu,
            ild,
            floor,
            band_of,
            rho,
            s,
            sk: Vec::new(),
            ci: Vec::new(),
            ct: Vec::new(),
            _v: core::marker::PhantomData,
        };
        obj.normalize(1.0, 1.0);
        obj
    }

    /// Sets the residual coefficients so the magnitude part is divided by `scale_mag`
    /// and the ILD part weighted by `ild_weight / scale_ild`.
    #[inline(always)]
    fn normalize(&mut self, scale_mag: f64, scale_ild: f64) {
        let b_n = self.b_n;
        self.sk = self.inv_mu.iter().map(|m| (m / scale_mag).scalar_sqrt()).collect();
        self.ct = self
            .inv_mu
            .iter()
            .map(|m| (self.rho * m / scale_mag).scalar_sqrt())
            .collect();
        self.ci = self
            .weights
            .iter()
            .map(|w| (self.s.ild_weight * w / (b_n as f64 * scale_ild)).scalar_sqrt())
            .collect();
    }

    /// One pass at `x` (with tangent `v` when `T` is dual): the residual sums, and with
    /// `out`, `J_r^T u` into it, where `u` is the residuals (`T = V`) or `J_r v` (`T =
    /// Dual<V, 1>`).
    #[inline(always)]
    fn pass<T: Lane<V>>(&self, x: &[f64], v: &[f64], out: Option<&mut [f64]>) -> Sums {
        let (n, dp, kn, b_n) = (self.n, self.dp, self.kn, self.b_n);
        let l = V::LANES;
        let blocks = dp / l;
        let rs = V::splat(self.s.smoothness.scalar_sqrt());
        let tiny = V::splat(1e-300);
        let zero = T::constant(V::ZERO);
        let mut out = out;
        let want = out.is_some();
        if let Some(o) = out.as_deref_mut() {
            o.fill(0.0);
        }
        let (mut t_mag, mut t_ild) = (Tally::<V>::new(), Tally::<V>::new());
        let (mut s_mag, mut s_tan2, mut s_cross) = (0.0, 0.0, 0.0);
        let mut energy = vec![zero; 2 * b_n * blocks];
        let mut prev_err = vec![zero; blocks];
        let (mut prev_pr, mut prev_pi) = (vec![V::ZERO; blocks], vec![V::ZERO; blocks]);
        let mut h = vec![zero; 2 * n];
        // Adjoint coefficients per direction block for this bin and the previous one
        // (which the smoothness residual still reaches), reduced one bin late.
        let (mut cur_r, mut cur_i) = (vec![V::ZERO; blocks], vec![V::ZERO; blocks]);
        let (mut prev_r, mut prev_i) = (vec![V::ZERO; blocks], vec![V::ZERO; blocks]);

        // Magnitude, smoothness and Tikhonov residuals with their adjoint, and band energies.
        for e in 0..2 {
            for k in 0..kn {
                let xo = (k * 2 + e) * 2 * n;
                let ct = self.ct[k];
                for (j, hj) in h.iter_mut().enumerate() {
                    let (xv, tv) = (x[xo + j], if T::TANGENT { v[xo + j] } else { x[xo + j] });
                    *hj = T::input(xv, tv);
                    s_mag += ct * ct * xv * xv;
                    if T::TANGENT {
                        s_tan2 += ct * ct * tv * tv;
                        s_cross += ct * ct * xv * tv;
                    }
                    if let Some(o) = out.as_deref_mut() {
                        o[xo + j] += ct * ct * tv;
                    }
                }
                let sk = V::splat(self.sk[k]);
                let at = (e * kn + k) * dp;
                let b = self.band_of[k];
                // Decode `T::GROUP` blocks at a time, every channel's broadcast shared.
                for (grp, ygrp) in self.yb.chunks_exact(n * 4 * l).enumerate() {
                    for part in 0..4 / T::GROUP {
                        let first = part * T::GROUP;
                        let mut zs = [(zero, zero); 4];
                        for (yc, hc) in ygrp.chunks_exact(4 * l).zip(h.as_chunks::<2>().0) {
                            for (g, z) in zs.iter_mut().enumerate().take(T::GROUP) {
                                let y = V::from_slice(&yc[(first + g) * l..][..l]);
                                z.0 = hc[0].mul_acc(y, z.0);
                                z.1 = hc[1].mul_acc(y, z.1);
                            }
                        }
                        for (g, &(zr, zi)) in zs.iter().enumerate().take(T::GROUP) {
                            let blk = grp * 4 + first + g;
                            let o = blk * l;
                            let p2 = zr * zr + zi * zi;
                            let a = (p2 + tiny).sqrt();
                            let err = a - load::<V>(&self.mag, at + o);
                            let c = load::<V>(&self.sw, o) * sk;
                            let rm = err * c;
                            t_mag.add(rm);
                            let mut da = c * rm.out();
                            let cs = c * rs;
                            let mut dprev = V::ZERO;
                            if k > 0 {
                                let r_s = (err - prev_err[blk]) * cs;
                                t_mag.add(r_s);
                                let us = r_s.out();
                                da = cs.mul_adde(us, da);
                                dprev = -(cs * us);
                            }
                            prev_err[blk] = err;
                            if b != usize::MAX {
                                let ea = (e * b_n + b) * blocks + blk;
                                energy[ea] = energy[ea] + p2;
                            }
                            if want {
                                // d|z| / dz = z / |z| at the linearization point. The smoothness
                                // residual also reaches back to the previous bin.
                                let inv = V::ONE / a.value();
                                let (pr, pi) = (zr.value() * inv, zi.value() * inv);
                                (cur_r[blk], cur_i[blk]) = (da * pr, da * pi);
                                if k > 0 {
                                    prev_r[blk] = dprev.mul_adde(prev_pr[blk], prev_r[blk]);
                                    prev_i[blk] = dprev.mul_adde(prev_pi[blk], prev_i[blk]);
                                }
                                (prev_pr[blk], prev_pi[blk]) = (pr, pi);
                            }
                        }
                    }
                }
                if let Some(o) = out.as_deref_mut() {
                    if k > 0 {
                        reduce(
                            &self.yt,
                            dp,
                            &prev_r,
                            &prev_i,
                            &mut o[((k - 1) * 2 + e) * 2 * n..][..2 * n],
                        );
                    }
                    core::mem::swap(&mut prev_r, &mut cur_r);
                    core::mem::swap(&mut prev_i, &mut cur_i);
                }
            }
            if let Some(o) = out.as_deref_mut() {
                reduce(
                    &self.yt,
                    dp,
                    &prev_r,
                    &prev_i,
                    &mut o[((kn - 1) * 2 + e) * 2 * n..][..2 * n],
                );
            }
        }

        // ILD residuals, with their adjoint scale per ear, band and direction block:
        // d ILD / dE = +-DB / E, dE / dz = 2 z.
        let (db, two_db) = (V::splat(DB), V::splat(2.0 * DB));
        let mut scale = vec![V::ZERO; 2 * b_n * blocks];
        for b in 0..b_n {
            let f = V::splat(self.floor[b]);
            for blk in 0..blocks {
                let o = blk * l;
                let left = energy[b * blocks + blk] + f;
                let right = energy[(b_n + b) * blocks + blk] + f;
                let ci = load::<V>(&self.ci, o);
                let ri = ((left / right).ln() * db - load::<V>(&self.ild, b * dp + o)) * ci;
                t_ild.add(ri);
                let g = ci * ri.out() * two_db;
                scale[b * blocks + blk] = g / left.value();
                scale[(b_n + b) * blocks + blk] = -(g / right.value());
            }
        }

        // The ILD adjoint of bin k in band b is `sum_d y_d s_d z_d = G h_k` with the
        // band's weighted Gram matrix `G = sum_d s_d y_d y_d^T` (`z_d = y_d^T h_k`), built
        // once per ear and band.
        if let Some(o) = out {
            let mut gram = vec![0.0; n * n];
            for e in 0..2 {
                for b in 0..b_n {
                    let sc = &scale[(e * b_n + b) * blocks..][..blocks];
                    for c in 0..n {
                        let row = &self.yt[c * dp..][..dp];
                        for c2 in c..n {
                            let row2 = &self.yt[c2 * dp..][..dp];
                            let mut acc = V::ZERO;
                            for (blk, &s) in sc.iter().enumerate() {
                                acc = (load::<V>(row, blk * l) * s).mul_adde(load::<V>(row2, blk * l), acc);
                            }
                            let g = acc.sum_elements();
                            (gram[c * n + c2], gram[c2 * n + c]) = (g, g);
                        }
                    }
                    for k in 0..kn {
                        if self.band_of[k] != b {
                            continue;
                        }
                        let xo = (k * 2 + e) * 2 * n;
                        for c in 0..n {
                            let (mut gr, mut gi) = (0.0, 0.0);
                            for c2 in 0..n {
                                gr += gram[c * n + c2] * x[xo + 2 * c2];
                                gi += gram[c * n + c2] * x[xo + 2 * c2 + 1];
                            }
                            o[xo + 2 * c] += gr;
                            o[xo + 2 * c + 1] += gi;
                        }
                    }
                }
            }
        }

        Sums {
            mag: s_mag + t_mag.val.sum_elements(),
            ild: t_ild.val.sum_elements(),
            tan2: s_tan2 + t_mag.tan2.sum_elements() + t_ild.tan2.sum_elements(),
            cross: s_cross + t_mag.cross.sum_elements() + t_ild.cross.sum_elements(),
        }
    }

    /// The cost at `x`.
    #[inline(always)]
    fn cost(&self, x: &[f64]) -> f64 {
        let s = self.pass::<V>(x, x, None);
        s.mag + s.ild
    }

    /// The cost at `x` and its gradient `2 J_r^T r` into `g`.
    #[inline(always)]
    fn gradient(&self, x: &[f64], g: &mut [f64]) -> f64 {
        let s = self.pass::<V>(x, x, Some(&mut *g));
        g.iter_mut().for_each(|v| *v *= 2.0);
        s.mag + s.ild
    }

    /// `out = J_r^T J_r v` at `x` (one dual pass), returning its sums (`|J v|^2`, `r . J
    /// v`).
    #[inline(always)]
    fn gn(&self, x: &[f64], v: &[f64], out: &mut [f64]) -> Sums {
        self.pass::<Dual<V, 1>>(x, v, Some(out))
    }
}

/// Refines `fr`, `fi` (`[ear][channel][bin]`) at bins `k0..bins` in place, with
/// vectors of type `V` across directions.
#[thermite::dispatch(V)]
pub(super) fn refine<V: TranscendentalMath<Element = f64> + DualValue>(
    p: &Problem<'_>,
    settings: IMagLs,
    fr: &mut [f64],
    fi: &mut [f64],
) {
    let (n, bins, k0) = (p.n, p.bins, p.k0);
    if k0 >= bins || settings.iterations == 0 {
        return;
    }
    let kn = bins - k0;
    let mut x = vec![0.0; kn * 2 * 2 * n];
    for k in 0..kn {
        for e in 0..2 {
            for c in 0..n {
                let at = (e * n + c) * bins + k0 + k;
                x[((k * 2 + e) * n + c) * 2] = fr[at];
                x[((k * 2 + e) * n + c) * 2 + 1] = fi[at];
            }
        }
    }
    let mut obj = Objective::<V>::new(p, settings);
    // Normalize both parts to 1 at the start: the magnitude part (with smoothness and
    // Tikhonov) and the ILD part, measured with unit weights.
    let s = obj.pass::<V>(&x, &x, None);
    let scale_ild = s.ild / settings.ild_weight.max(1e-300);
    obj.normalize(
        if s.mag > 0.0 { s.mag } else { 1.0 },
        if scale_ild > 0.0 { scale_ild } else { 1.0 },
    );
    match settings.solver {
        Solver::Lbfgs => lbfgs(&obj, &mut x, settings.iterations),
        Solver::GaussNewton => gauss_newton(&obj, &mut x, settings.iterations, settings.cg_iterations),
    }
    for k in 0..kn {
        for e in 0..2 {
            for c in 0..n {
                let at = (e * n + c) * bins + k0 + k;
                fr[at] = x[((k * 2 + e) * n + c) * 2];
                fi[at] = x[((k * 2 + e) * n + c) * 2 + 1];
            }
        }
    }
}

#[inline(always)]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `out = (J_r^T J_r + mu I) v` at `x`.
#[inline(always)]
fn gn_product<V: TranscendentalMath<Element = f64> + DualValue>(
    obj: &Objective<V>,
    x: &[f64],
    v: &[f64],
    mu: f64,
    out: &mut [f64],
) {
    obj.gn(x, v, out);
    for (o, &vv) in out.iter_mut().zip(v) {
        *o += mu * vv;
    }
}

/// Conjugate gradients from `p = 0` on `(J^T J + mu I) p = -g`, at most `iterations`,
/// stopping at a 0.1 relative residual.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn cg<V: TranscendentalMath<Element = f64> + DualValue>(
    obj: &Objective<V>,
    x: &[f64],
    g: &[f64],
    mu: f64,
    iterations: usize,
    p: &mut [f64],
    r: &mut [f64],
    d: &mut [f64],
    hd: &mut [f64],
) {
    p.fill(0.0);
    for (ri, gi) in r.iter_mut().zip(g) {
        *ri = -gi;
    }
    d.copy_from_slice(r);
    let mut rr = dot(r, r);
    let stop = 0.01 * rr;
    for _ in 0..iterations {
        gn_product(obj, x, d, mu, hd);
        let dhd = dot(d, hd);
        if dhd <= 0.0 {
            break;
        }
        let alpha = rr / dhd;
        for i in 0..p.len() {
            p[i] += alpha * d[i];
            r[i] -= alpha * hd[i];
        }
        let rr_new = dot(r, r);
        if rr_new <= stop {
            break;
        }
        let beta = rr_new / rr;
        rr = rr_new;
        for i in 0..d.len() {
            d[i] = r[i] + beta * d[i];
        }
    }
}

/// Damped Gauss-Newton (Levenberg-Marquardt damping `mu`), each step by at most
/// `cg_iterations` of conjugate gradients.
#[inline(always)]
fn gauss_newton<V: TranscendentalMath<Element = f64> + DualValue>(
    obj: &Objective<V>,
    x: &mut [f64],
    iterations: usize,
    cg_iterations: usize,
) {
    let len = x.len();
    let (mut g, mut p, mut r, mut d, mut hd, mut x_new) = (
        vec![0.0; len],
        vec![0.0; len],
        vec![0.0; len],
        vec![0.0; len],
        vec![0.0; len],
        vec![0.0; len],
    );
    let mut f = obj.gradient(x, &mut g);
    // `g` = J^T r (half the gradient).
    g.iter_mut().for_each(|v| *v *= 0.5);
    let gg = dot(&g, &g);
    if gg == 0.0 {
        return;
    }
    // Initial damping: a small fraction of the curvature along the gradient.
    gn_product(obj, x, &g, 0.0, &mut hd);
    let mut mu = 1e-3 * dot(&g, &hd) / gg;
    for _ in 0..iterations {
        cg(obj, x, &g, mu, cg_iterations, &mut p, &mut r, &mut d, &mut hd);
        // Accept if the cost falls, otherwise raise the damping and re-solve.
        let mut accepted = false;
        for _ in 0..8 {
            for i in 0..len {
                x_new[i] = x[i] + p[i];
            }
            let f_new = obj.cost(&x_new);
            if f_new < f {
                x.copy_from_slice(&x_new);
                let done = (f - f_new) <= 1e-10 * f;
                f = obj.gradient(x, &mut g);
                g.iter_mut().for_each(|v| *v *= 0.5);
                mu *= 0.3;
                accepted = true;
                if done {
                    return;
                }
                break;
            }
            mu *= 10.0;
            cg(obj, x, &g, mu, cg_iterations, &mut p, &mut r, &mut d, &mut hd);
        }
        if !accepted {
            return;
        }
    }
}

/// Limited-memory BFGS (Nocedal, "Updating quasi-Newton matrices with limited storage",
/// Math. Comp. 35, 1980: the two-loop recursion) with a backtracking Armijo line search.
#[inline(always)]
fn lbfgs<V: TranscendentalMath<Element = f64> + DualValue>(
    obj: &Objective<V>,
    x: &mut [f64],
    iterations: usize,
) {
    const M: usize = 10;
    let len = x.len();
    let mut g = vec![0.0; len];
    let mut f = obj.gradient(x, &mut g);
    let (mut s_hist, mut y_hist, mut rho_hist): (Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<f64>) =
        (Vec::new(), Vec::new(), Vec::new());
    let mut dir = vec![0.0; len];
    let mut alpha = [0.0; M];
    let (mut x_new, mut g_new) = (vec![0.0; len], vec![0.0; len]);
    for it in 0..iterations {
        // Two-loop recursion: dir = -H g.
        dir.copy_from_slice(&g);
        for i in (0..s_hist.len()).rev() {
            alpha[i] = rho_hist[i] * dot(&s_hist[i], &dir);
            for (v, y) in dir.iter_mut().zip(&y_hist[i]) {
                *v -= alpha[i] * y;
            }
        }
        if let (Some(s), Some(y)) = (s_hist.last(), y_hist.last()) {
            let gamma = dot(s, y) / dot(y, y);
            dir.iter_mut().for_each(|v| *v *= gamma);
        } else {
            // First step: a unit-length move along the gradient's direction.
            let norm = dot(&g, &g).scalar_sqrt();
            if norm == 0.0 {
                return;
            }
            dir.iter_mut().for_each(|v| *v /= norm);
        }
        for i in 0..s_hist.len() {
            let beta = rho_hist[i] * dot(&y_hist[i], &dir);
            for (v, s) in dir.iter_mut().zip(&s_hist[i]) {
                *v += (alpha[i] - beta) * s;
            }
        }
        dir.iter_mut().for_each(|v| *v = -*v);
        let slope = dot(&g, &dir);
        if slope >= 0.0 {
            // Not a descent direction: restart from the gradient.
            s_hist.clear();
            y_hist.clear();
            rho_hist.clear();
            if it + 1 < iterations {
                continue;
            }
            return;
        }
        // Backtracking line search.
        let mut step = 1.0;
        let mut accepted = None;
        for _ in 0..40 {
            for i in 0..len {
                x_new[i] = x[i] + step * dir[i];
            }
            let f_new = obj.gradient(&x_new, &mut g_new);
            if f_new <= f + 1e-4 * step * slope {
                accepted = Some(f_new);
                break;
            }
            step *= 0.5;
        }
        let Some(f_new) = accepted else {
            return;
        };
        let mut s = vec![0.0; len];
        let mut y = vec![0.0; len];
        for i in 0..len {
            s[i] = x_new[i] - x[i];
            y[i] = g_new[i] - g[i];
        }
        let sy = dot(&s, &y);
        x.copy_from_slice(&x_new);
        g.copy_from_slice(&g_new);
        let done = (f - f_new).abs() <= 1e-10 * f.abs();
        f = f_new;
        if sy > 1e-300 {
            if s_hist.len() == M {
                s_hist.remove(0);
                y_hist.remove(0);
                rho_hist.remove(0);
            }
            s_hist.push(s);
            y_hist.push(y);
            rho_hist.push(1.0 / sy);
        }
        if done {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type V4 = thermite::backend::scalar::f64x4;

    /// Deterministic values in -1...1.
    fn noise(len: usize, seed: u64) -> Vec<f64> {
        (0..len as u64)
            .map(|i| 2.0 * thermite_dsp::math::rnd1(seed.wrapping_mul(0x9e37) ^ i) - 1.0)
            .collect()
    }

    /// A small random problem: 13 directions (padded to 16), 4 channels, 9 fitted bins
    /// in 2 bands.
    struct Small {
        y: Vec<f64>,
        hre: Vec<f64>,
        him: Vec<f64>,
        weights: Vec<f64>,
    }

    const D_N: usize = 13;
    const BANDS: [(usize, usize); 2] = [(3, 7), (7, 12)];

    impl Small {
        fn new() -> Self {
            let (n, bins) = (4, 12);
            Self {
                y: noise(D_N * n, 1),
                hre: noise(2 * D_N * bins, 2),
                him: noise(2 * D_N * bins, 3),
                weights: noise(D_N, 4).iter().map(|v| (1.5 + v) / (1.5 * D_N as f64)).collect(),
            }
        }

        fn problem(&self) -> Problem<'_> {
            Problem {
                y: &self.y,
                n: 4,
                hre: &self.hre,
                him: &self.him,
                bins: 12,
                k0: 3,
                weights: &self.weights,
                bands: &BANDS,
                regularization: 1e-3,
            }
        }
    }

    fn settings() -> IMagLs {
        IMagLs {
            ild_weight: 0.7,
            ..IMagLs::new()
        }
    }

    /// The analytic gradient `2 J_r^T r` against central differences of the cost.
    #[test]
    fn gradient_matches_finite_differences() {
        let small = Small::new();
        let p = small.problem();
        let mut obj = Objective::<V4>::new(&p, settings());
        obj.normalize(1.3, 2.1);
        let mut x = noise(9 * 4 * 4, 5);
        x.iter_mut().for_each(|v| *v *= 0.8);
        let mut g = vec![0.0; x.len()];
        obj.gradient(&x, &mut g);
        let h = 1e-6;
        let mut worst = 0.0f64;
        for i in 0..x.len() {
            let keep = x[i];
            x[i] = keep + h;
            let up = obj.cost(&x);
            x[i] = keep - h;
            let down = obj.cost(&x);
            x[i] = keep;
            let fd = (up - down) / (2.0 * h);
            worst = worst.max((fd - g[i]).abs() / (1e-6 + fd.abs().max(g[i].abs())));
        }
        assert!(worst < 1e-5, "worst relative gradient error {worst}");
    }

    /// The dual pass against the value pass: `r . J v` (dual) equals `g . v / 2` with
    /// the gradient `g` from the adjoint, and `v . J^T J v` (dual adjoint) equals `|J
    /// v|^2` (dual tangents), so the Gauss-Newton product is `J^T` of the same `J v`.
    #[test]
    fn dual_pass_matches_adjoint() {
        let small = Small::new();
        let p = small.problem();
        let obj = Objective::<V4>::new(&p, settings());
        let x = noise(9 * 4 * 4, 6);
        let v = noise(x.len(), 7);
        let mut g = vec![0.0; x.len()];
        obj.gradient(&x, &mut g);
        let mut jtjv = vec![0.0; x.len()];
        let s = obj.gn(&x, &v, &mut jtjv);
        let half_gv = 0.5 * dot(&g, &v);
        assert!(
            (s.cross - half_gv).abs() <= 1e-10 * half_gv.abs().max(s.cross.abs()),
            "r.Jv {} vs g.v/2 {half_gv}",
            s.cross
        );
        let vjv = dot(&v, &jtjv);
        assert!(
            (vjv - s.tan2).abs() <= 1e-10 * vjv.abs().max(s.tan2),
            "v.J^TJv {vjv} vs |Jv|^2 {}",
            s.tan2
        );
    }

    /// Both solvers lower the cost from a perturbed start.
    #[test]
    fn solvers_descend() {
        let small = Small::new();
        let p = small.problem();
        let obj = Objective::<V4>::new(&p, settings());
        let x0: Vec<f64> = noise(9 * 4 * 4, 8);
        let f0 = obj.cost(&x0);
        for solver in [Solver::Lbfgs, Solver::GaussNewton] {
            let mut x = x0.clone();
            match solver {
                Solver::Lbfgs => lbfgs(&obj, &mut x, 30),
                Solver::GaussNewton => gauss_newton(&obj, &mut x, 10, 10),
            }
            let f = obj.cost(&x);
            assert!(f < 0.5 * f0, "{solver:?}: cost {f0} -> {f}");
        }
    }
}
