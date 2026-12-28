//! Exponential decays over a noise floor, fitted to an impulse response's energy decay.
//!
//! A measured impulse response decays into the background noise of the measurement.
//! Schroeder's energy decay curve (EDC, backward-integrated energy) then bends up
//! toward a straight line, and decay times read from it run long. The model here
//! accounts for the noise instead of truncating it: from the onset, with `L` samples to
//! the end of the response,
//!
//! ```math
//! \mathrm{EDC}(n) = \sum_{k=1}^{K} A_k \left(r_k^{\,n} - r_k^{\,L}\right) + N (L - n),
//! \qquad r_k = 10^{-6 / (f_s T_k)},
//! ```
//!
//! `K` decays with 60 dB times `T_k` and levels `A_k`, plus noise of energy `N` per
//! sample. It is exactly the EDC of a response whose energy per sample is `sum_k a_k
//! r_k^n + N` (with `A_k = a_k / (1 - r_k)`), and the model fitted by Xiang and Goggans
//! (JASA 110, 2001, Bayesian decay analysis) and by DecayFitNet (Gotz, Falcon Perez,
//! Schlecht, Pulkki, JASA 151, 2022). Two decays describe coupled rooms (a hall seen
//! from a small stage house) and IRs whose early part decays faster than the tail.
//!
//! [`fit_decay`] fits it by Levenberg-Marquardt on the EDC in dB, at evenly spaced
//! points from the onset to `1 - tail_cut` of the length (the last points have too
//! little energy left to mean anything), with the exact Jacobian from forward-mode
//! [`Dual`] numbers in log parameters (`ln A_k`, `ln T_k`, `ln N`, so levels and times
//! stay positive). Each `K` from 1 to `max_slopes` is fitted from several starts and
//! the order with the lowest Bayesian information criterion is kept.

use alloc::vec::Vec;
use core::f64::consts::{LN_10, SQRT_2};
use thermite::prelude::*;
use thermite_dual::Dual;

use super::{Eval, MAX_PARAMS, levenberg_marquardt};
use crate::reverb::analysis::{band, decay_time};
use crate::reverb::geq::{OCTAVE_BANDS, active_bands, octave_centers};

/// Most decays [`fit_decay`] fits.
pub const MAX_SLOPES: usize = 3;

/// A residual RMS below this many dB counts as an exact fit when comparing model
/// orders, so rounding noise cannot buy extra decays.
const EXACT_DB: f64 = 1e-3;

/// Least fall in dB over the response for a fitted decay to count as one.
const MIN_DECAY_DB: f64 = 10.0;

/// One exponential decay of a [`DecayFit`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Slope {
    /// `A_k`: the decay's EDC at the onset, in the response's energy units (`sum h^2`).
    pub level: f64,
    /// `T_k`: time to fall 60 dB, in seconds.
    pub t60: f64,
}

/// Settings of [`fit_decay`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecayFitOptions {
    /// Most decays to try, 1 to [`MAX_SLOPES`]. The fit keeps the best-scoring count.
    pub max_slopes: usize,
    /// EDC points fitted, evenly spaced (fewer if the response is shorter).
    pub points: usize,
    /// Fraction of the response at the end left out of the fit.
    pub tail_cut: f64,
    /// Fraction of the response at the end whose mean energy seeds the noise level.
    pub noise_tail: f64,
    /// First sample of the decay. `None`: the first sample within 20 dB of the peak
    /// (the onset criterion of ISO 3382-1).
    pub onset: Option<usize>,
}

impl Default for DecayFitOptions {
    /// Up to two decays at 400 points, the last 5% left out, the noise seeded from the
    /// last 10%, onset detected.
    fn default() -> Self {
        Self {
            max_slopes: 2,
            points: 400,
            tail_cut: 0.05,
            noise_tail: 0.1,
            onset: None,
        }
    }
}

/// A fitted energy decay. See the module docs for the model. Sample indices `n` count
/// from the onset.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecayFit {
    /// The decays, fastest first. Only the first [`count`](Self::count) are used.
    pub slopes: [Slope; MAX_SLOPES],
    /// Number of decays the fit chose.
    pub count: usize,
    /// `N`: noise energy per sample.
    pub noise: f64,
    /// Onset sample in the input response.
    pub onset: usize,
    /// `L`: samples from the onset to the end of the response.
    pub len: usize,
    /// Sample rate in Hz.
    pub sample_rate: f64,
    /// RMS of the fit's residuals in dB.
    pub rms_db: f64,
    /// The response's measured energy from the onset to the end (`sum h^2`, noise
    /// included).
    pub energy: f64,
}

impl DecayFit {
    /// The decays in use, fastest first.
    pub fn slopes(&self) -> &[Slope] {
        &self.slopes[..self.count]
    }

    /// Per-sample energy ratio `r_k` of each decay.
    fn ratio(&self, s: &Slope) -> f64 {
        (-6.0 * LN_10 / (s.t60 * self.sample_rate)).scalar_exp()
    }

    /// The model EDC at `n`, decays plus noise.
    pub fn edc(&self, n: usize) -> f64 {
        self.decay_edc(n) + self.noise * self.len.saturating_sub(n) as f64
    }

    /// The decays' share of the EDC at `n`: the EDC with the noise removed, as if the
    /// measurement had none.
    pub fn decay_edc(&self, n: usize) -> f64 {
        let (n, len) = (n.min(self.len) as f64, self.len as f64);
        let mut e = 0.0;
        for s in self.slopes() {
            let r = self.ratio(s);
            e += s.level * (r.scalar_powf(n) - r.scalar_powf(len));
        }
        e
    }

    /// The decays' energy per sample at `n` (`EDC(n) - EDC(n + 1)` without the noise):
    /// at a time and band, the energy decay relief of the noise-free response.
    pub fn density(&self, n: usize) -> f64 {
        let n = n as f64;
        let mut d = 0.0;
        for s in self.slopes() {
            let r = self.ratio(s);
            d += s.level * r.scalar_powf(n) * (1.0 - r);
        }
        d
    }

    /// The T30 (ISO 3382-1: a line through the EDC from -5 to -35 dB) of the decays
    /// alone, continued past the end of the response: the T30 the measurement would
    /// read without its noise or truncation. One decay's own `t60`, or for several, the
    /// time the -5...-35 dB fit gives their sum. The input to
    /// [`Fdn::set_octave_t30`](crate::reverb::fdn::Fdn::set_octave_t30) when the fit
    /// was per octave ([`fit_octave_decays`]).
    pub fn t30(&self) -> Option<f64> {
        const GRID: usize = 4096;
        let slopes = self.slopes();
        let slowest = slopes.iter().fold(0.0f64, |m, s| m.max(s.t60));
        // Every decay falls at least as fast as the slowest, so the sum is 35 dB down
        // by 35/60 of the slowest T60.
        let step = (0.6 * slowest * self.sample_rate / (GRID - 1) as f64).max(1.0);
        let ratios: Vec<f64> = slopes.iter().map(|s| self.ratio(s)).collect();
        let total: f64 = slopes.iter().map(|s| s.level).sum();
        let db: Vec<f64> = (0..GRID)
            .map(|i| {
                let n = i as f64 * step;
                let e: f64 = slopes.iter().zip(&ratios).map(|(s, r)| s.level * r.scalar_powf(n)).sum();
                10.0 * (e / total).scalar_log10()
            })
            .collect();
        decay_time(&db, self.sample_rate / step, -5.0, -35.0)
    }

    /// [`density`](Self::density) at sample `n` of the input response (the onset's
    /// density before the onset).
    pub fn density_at(&self, n: usize) -> f64 {
        self.density(n.saturating_sub(self.onset))
    }

    /// The decays' energy from the onset on, from the measurement itself: the measured
    /// [`energy`](Self::energy) less the fitted noise's share `N L`, plus the fitted
    /// decays' continuation past the end of the response. The model only enters
    /// through the two corrections, so a poor slope fit moves it little. Compare
    /// [`remaining_at`](Self::remaining_at), which is all model.
    pub fn measured_remaining(&self) -> f64 {
        let len = self.len as f64;
        let tail: f64 = self.slopes().iter().map(|s| s.level * self.ratio(s).scalar_powf(len)).sum();
        (self.energy - self.noise * len).max(0.0) + tail
    }

    /// The decays' energy from sample `n` of the input response on, continued past its
    /// end: `sum_k A_k r_k^(n - onset)`, the noise-free and untruncated EDC (all of it
    /// before the onset). Per octave band, the energy decay relief at `n`.
    pub fn remaining_at(&self, n: usize) -> f64 {
        let n = n.saturating_sub(self.onset) as f64;
        self.slopes().iter().map(|s| s.level * self.ratio(s).scalar_powf(n)).sum()
    }

    /// First sample at which the decays' energy per sample falls to the noise's: where
    /// the response sinks into the background. `None` if it stays above the noise to
    /// the end.
    pub fn noise_crossing(&self) -> Option<usize> {
        if self.density(self.len) > self.noise {
            return None;
        }
        // The density falls monotonically: bisect for the first sample at or below.
        let (mut lo, mut hi) = (0, self.len);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.density(mid) > self.noise {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        Some(lo)
    }
}

type D = Dual<f64, MAX_PARAMS>;

#[inline(always)]
fn dual_exp(x: D) -> D {
    let e = x.re.scalar_exp();
    x.chain(e, e)
}

#[inline(always)]
fn dual_ln(x: D) -> D {
    x.chain(x.re.scalar_ln(), 1.0 / x.re)
}

/// What one model order is fitted to: normalized EDC samples in nepers (`ln`).
struct Target {
    /// Sample index `n` of each point.
    n: Vec<f64>,
    /// `ln(EDC(n) / EDC(0))` at each point.
    ln_edc: Vec<f64>,
    /// `L`.
    len: f64,
    /// `ln(10^6) / f_s`: `r^n = exp(-c n / T)`.
    c: f64,
}

impl Target {
    /// Cost, gradient and Gauss-Newton matrix of `k` decays at `x = [ln A_1, ln T_1,
    /// ..., ln N]`, residuals `ln model - ln EDC`.
    fn eval(&self, k: usize, x: &[f64; MAX_PARAMS]) -> Eval {
        let p = 2 * k + 1;
        let mut v = [D::constant(0.0); MAX_PARAMS];
        for (i, vi) in v.iter_mut().enumerate().take(p) {
            *vi = D::variable(x[i], i);
        }
        // Per decay: ln A and the rate c / T = c exp(-ln T).
        let mut rate = [D::constant(0.0); MAX_SLOPES];
        for j in 0..k {
            rate[j] = dual_exp(-v[2 * j + 1]) * self.c;
        }
        let noise = dual_exp(v[2 * k]);
        let mut end = [D::constant(0.0); MAX_SLOPES];
        for j in 0..k {
            end[j] = dual_exp(v[2 * j] - rate[j] * self.len);
        }
        let mut cost = 0.0;
        let mut g = [0.0; MAX_PARAMS];
        let mut a = [[0.0; MAX_PARAMS]; MAX_PARAMS];
        for (&n, &t) in self.n.iter().zip(&self.ln_edc) {
            let mut m = noise * (self.len - n);
            for j in 0..k {
                m = m + dual_exp(v[2 * j] - rate[j] * n) - end[j];
            }
            let r = dual_ln(m) - t;
            cost += r.re * r.re;
            for i in 0..p {
                g[i] += r.dual[i] * r.re;
                for l in 0..=i {
                    a[i][l] += r.dual[i] * r.dual[l];
                }
            }
        }
        for i in 0..p {
            for l in 0..i {
                a[l][i] = a[i][l];
            }
        }
        (cost, g, a)
    }

    /// Fits `k` decays from each start (`(A, T)` pairs, then `N`), keeping the lowest
    /// cost: `(cost, parameters)`.
    fn fit(&self, k: usize, starts: &[[f64; MAX_PARAMS]]) -> (f64, [f64; MAX_PARAMS]) {
        let mut best = (f64::INFINITY, [0.0; MAX_PARAMS]);
        for s in starts {
            let mut x = [0.0; MAX_PARAMS];
            for j in 0..k {
                x[2 * j] = s[2 * j].scalar_ln();
                x[2 * j + 1] = s[2 * j + 1].scalar_ln();
            }
            x[2 * k] = s[2 * k].scalar_ln();
            let cost = levenberg_marquardt(&mut x, 2 * k + 1, 300, |x| self.eval(k, x));
            if cost < best.0 {
                best = (cost, x);
            }
        }
        best
    }
}

/// Starting points for `k` decays from the best `k - 1` fit (`prev`, linear
/// parameters, decays fastest first, noise last): each splits one decay or adds one
/// slower or faster than all of them.
fn starts_from(prev: &[f64; MAX_PARAMS], k: usize) -> Vec<[f64; MAX_PARAMS]> {
    let m = k - 1;
    let noise = prev[2 * m];
    let mut out = Vec::new();
    let mut push = |slopes: &[(f64, f64)]| {
        let mut s = [0.0; MAX_PARAMS];
        for (j, &(a, t)) in slopes.iter().enumerate() {
            s[2 * j] = a;
            s[2 * j + 1] = t;
        }
        s[2 * k] = noise;
        out.push(s);
    };
    let old: Vec<(f64, f64)> = (0..m).map(|j| (prev[2 * j], prev[2 * j + 1])).collect();
    for split in 0..m {
        let (a, t) = old[split];
        for &(fa, ft_fast, ft_slow) in &[(0.9, 0.5, 2.0), (0.5, 0.7, 1.5), (0.99, 1.0, 4.0), (0.9, 0.25, 1.0)] {
            let mut s = old.clone();
            s[split] = (a * fa, t * ft_fast);
            s.insert(split + 1, (a * (1.0 - fa), t * ft_slow));
            push(&s);
        }
    }
    let (a_last, t_last) = old[m - 1];
    let mut s = old.clone();
    s.push((a_last * 0.01, t_last * 3.0));
    push(&s);
    let (a_first, t_first) = old[0];
    let mut s = old;
    s.insert(0, (a_first, t_first * 0.3));
    push(&s);
    out
}

/// The first sample of `h` within 20 dB of its peak (the onset criterion of ISO
/// 3382-1), or `None` if `h` is silent.
pub fn onset(h: &[f64]) -> Option<usize> {
    let peak = h.iter().fold(0.0f64, |m, v| m.max(v * v));
    if !(peak > 0.0) {
        return None;
    }
    h.iter().position(|v| v * v >= 0.01 * peak)
}

/// Fits decays and a noise floor to the energy decay of `h` (module docs), leaving out
/// exact zeros at its end. `None` if
/// the response is silent, too short (under 8 samples past the onset), or holds no
/// usable decay: every candidate had a decay falling less than 10 dB over the response
/// (indistinguishable from the noise floor) or starting less than 10 dB above it.
pub fn fit_decay(h: &[f64], sample_rate: f64, options: &DecayFitOptions) -> Option<DecayFit> {
    let onset = match options.onset {
        Some(n) => n,
        None => onset(h)?,
    };
    let h = &h[onset.min(h.len())..];
    // Trailing digital silence has no energy to take a logarithm of.
    let mut len = h.len();
    while len > 0 && h[len - 1] * h[len - 1] == 0.0 {
        len -= 1;
    }
    let h = &h[..len];
    if len < 8 {
        return None;
    }

    // EDC normalized to 1 at the onset, and the backward sums of h^4 for its scatter.
    let mut edc = alloc::vec![0.0; len];
    let mut quartic = alloc::vec![0.0; len];
    let (mut acc, mut acc4) = (0.0, 0.0);
    for i in (0..len).rev() {
        let e = h[i] * h[i];
        acc += e;
        acc4 += e * e;
        edc[i] = acc;
        quartic[i] = acc4;
    }
    let total = edc[0];
    for e in &mut edc {
        *e /= total;
    }

    let fit_len = ((len as f64 * (1.0 - options.tail_cut)) as usize).clamp(2, len - 1);
    let points = options.points.clamp(2, fit_len);
    let mut n = Vec::with_capacity(points);
    let mut ln_edc = Vec::with_capacity(points);
    // Expected squared scatter of the points' ln EDC if the response is Gaussian noise
    // under a smooth envelope e: var(sum g^2 e) = 2 sum e^2 and E[h^4] = 3 e^2, so the
    // relative variance of EDC(n) is (2/3) sum h^4 / (sum h^2)^2.
    let mut scatter = 0.0;
    for i in 0..points {
        let idx = (i * (fit_len - 1) + (points - 1) / 2) / (points - 1);
        n.push(idx as f64);
        ln_edc.push(edc[idx].scalar_ln());
        let e = edc[idx] * total;
        scatter += 2.0 / 3.0 * quartic[idx] / (e * e);
    }
    let target = Target {
        n,
        ln_edc,
        len: len as f64,
        c: 6.0 * LN_10 / sample_rate,
    };

    // Seeds: noise from the tail's mean energy, one decay from a line through the
    // EDC with that noise taken out.
    let tail = ((len as f64 * options.noise_tail) as usize).clamp(1, len);
    let mut noise = 0.0;
    for v in &h[len - tail..] {
        noise += v * v;
    }
    let noise = (noise / (tail as f64 * total)).max(1e-15 / len as f64);
    let compensated: Vec<f64> = (0..fit_len)
        .map(|i| {
            let c = edc[i] - noise * (len - i) as f64;
            if c > 0.0 { 10.0 * c.scalar_log10() } else { f64::NEG_INFINITY }
        })
        .collect();
    let t0 = decay_time(&compensated, sample_rate, -5.0, -25.0)
        .or_else(|| decay_time(&compensated, sample_rate, -5.0, -15.0))
        .or_else(|| decay_time(&compensated, sample_rate, 0.0, -10.0))
        .unwrap_or(0.25 * len as f64 / sample_rate);
    let a0 = (1.0 - noise * len as f64).max(1e-6);

    let points = target.n.len() as f64;
    // A fit within the EDC's own random scatter is as good as exact: the residuals of
    // an EDC are cumulative sums, strongly correlated, and the information criterion
    // (which assumes independent ones) would otherwise buy decays to follow the
    // scatter.
    let floor = scatter.max(points * (EXACT_DB * LN_10 / 10.0) * (EXACT_DB * LN_10 / 10.0));
    let bic = |cost: f64, k: usize| points * (cost.max(floor) / points).scalar_ln() + (2 * k + 1) as f64 * points.scalar_ln();

    let mut seed = [0.0; MAX_PARAMS];
    (seed[0], seed[1], seed[2]) = (a0, t0, noise);
    let (mut cost, mut x) = target.fit(1, &[seed]);
    // A usable fit: every decay finite and falling at least MIN_DECAY_DB over the
    // response (slower ones cannot be told from the noise floor, often a stationary
    // background such as wind), and the decays starting MIN_DECAY_DB above the noise
    // (energy per sample), so they fall that far before meeting it.
    let max_t60 = 60.0 / MIN_DECAY_DB * len as f64 / sample_rate;
    let valid = |k: usize, x: &[f64; MAX_PARAMS]| {
        let mut start = 0.0;
        for j in 0..k {
            let (a, t) = (x[2 * j].scalar_exp(), x[2 * j + 1].scalar_exp());
            if !(a.is_finite() && t > 0.0 && t <= max_t60) {
                return false;
            }
            start += a * (1.0 - (-target.c / t).scalar_exp());
        }
        start > (MIN_DECAY_DB * 0.1 * LN_10).scalar_exp() * x[2 * k].scalar_exp()
    };
    let mut best = valid(1, &x).then(|| (bic(cost, 1), 1, cost, x));
    for k in 2..=options.max_slopes.clamp(1, MAX_SLOPES) {
        // Previous order's parameters, linear and sorted fastest first.
        let m = k - 1;
        let mut prev = [0.0; MAX_PARAMS];
        let mut slopes: Vec<(f64, f64)> = (0..m).map(|j| (x[2 * j].scalar_exp(), x[2 * j + 1].scalar_exp())).collect();
        slopes.sort_by(|p, q| p.1.total_cmp(&q.1));
        for (j, &(a, t)) in slopes.iter().enumerate() {
            prev[2 * j] = a;
            prev[2 * j + 1] = t;
        }
        prev[2 * m] = x[2 * m].scalar_exp();
        (cost, x) = target.fit(k, &starts_from(&prev, k));
        let score = bic(cost, k);
        if valid(k, &x) && best.is_none_or(|b| score < b.0) {
            best = Some((score, k, cost, x));
        }
    }

    let (_, count, cost, x) = best?;
    let mut slopes = [Slope { level: 0.0, t60: 0.0 }; MAX_SLOPES];
    for (j, s) in slopes.iter_mut().enumerate().take(count) {
        *s = Slope {
            level: x[2 * j].scalar_exp() * total,
            t60: x[2 * j + 1].scalar_exp(),
        };
    }
    slopes[..count].sort_by(|p, q| p.t60.total_cmp(&q.t60));
    Some(DecayFit {
        slopes,
        count,
        noise: x[2 * count].scalar_exp() * total,
        onset,
        len,
        sample_rate,
        rms_db: (cost / points).scalar_sqrt() * 10.0 / LN_10,
        energy: total,
    })
}

/// [`fit_decay`] per octave band (centres [`octave_centers`], 31.25 Hz to 16 kHz,
/// edges a half octave either side, as [`analysis::band`](crate::reverb::analysis::band)
/// filters them). Bands from [`active_bands`] up are `None`, as are silent bands.
pub fn fit_octave_decays(h: &[f64], sample_rate: f64, options: &DecayFitOptions) -> [Option<DecayFit>; OCTAVE_BANDS] {
    let mut out = [None; OCTAVE_BANDS];
    let bands = active_bands::<f64>(sample_rate as u32);
    for (b, fc) in octave_centers::<f64>().into_iter().enumerate().take(bands) {
        let x = band(h, sample_rate, fc / SQRT_2, fc * SQRT_2);
        out[b] = fit_decay(&x, sample_rate, options);
    }
    out
}
