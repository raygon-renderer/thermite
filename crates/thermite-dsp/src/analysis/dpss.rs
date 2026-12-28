//! Discrete prolate spheroidal sequences (Slepian tapers), after D. Slepian, "Prolate
//! spheroidal wave functions, Fourier analysis, and uncertainty - V: the discrete case"
//! (Bell System Technical Journal 57(5), 1978), computed as in D. B. Percival and A. T.
//! Walden, "Spectral Analysis for Physical Applications" (Cambridge University Press,
//! 1993, section 8.3), and the symmetric tridiagonal eigensolver they need.
//!
//! Among sequences of length `M`, the `k`-th DPSS `$v^{(k)}$` has the largest fraction
//! `$\lambda_k$` of its energy in the band `$|f| < W$` (cycles per sample) among those
//! orthogonal to the first `k`: the eigenvectors of the "sinc" matrix
//!
//! ```math
//! \rho_{mn} = \frac{\sin 2\pi W (m - n)}{\pi (m - n)}, \quad \rho_{nn} = 2W,
//! \qquad \rho\, v^{(k)} = \lambda_k v^{(k)}, \quad 1 > \lambda_0 > \lambda_1 > \dots > 0 .
//! ```
//!
//! About `$2 M W$` of the `$\lambda_k$` are near 1 (the Shannon number) and the rest fall
//! to 0. The sinc matrix itself is useless for the vectors (its eigenvalues cluster at 1
//! and 0, so its eigenvectors are ill determined). The same vectors are the eigenvectors of
//! the tridiagonal matrix that commutes with it (Slepian eq 14)
//!
//! ```math
//! T_{t,t} = \left(\tfrac{M - 1 - 2t}{2}\right)^2 \cos 2\pi W, \qquad
//! T_{t-1,t} = T_{t,t-1} = \tfrac12 t (M - t),
//! ```
//!
//! whose eigenvalues are well separated, and the `k`-th largest of which belongs to
//! `$v^{(k)}$`.
//!
//! The solver ([`eigh_tridiagonal_top`]) is Sturm-sequence bisection for the eigenvalues
//! and inverse iteration for the vectors (J. H. Wilkinson, "The Algebraic Eigenvalue
//! Problem", Oxford 1965, chapter 5; W. Barth, R. S. Martin and J. H. Wilkinson,
//! "Calculation of the eigenvalues of a symmetric tridiagonal matrix by the method of
//! bisection", Numer. Math. 9, 1967), chosen over implicit QL because only the top `K` of
//! `M` pairs are wanted: bisection plus inverse iteration costs `O(K M)` (times the
//! bisection steps), QL with vectors `$O(M^2)$` or more. `T` is persymmetric, so every
//! DPSS is symmetric (`k` even) or antisymmetric (`k` odd), Slepian eq 23, so the problem
//! splits into two half-size tridiagonals, one per parity. That halves the work, makes the
//! tapers exactly (anti)symmetric, and leaves each half with every other eigenvalue, so
//! the gaps the vectors' accuracy depends on double.
//!
//! The concentrations come from the tapers' autocorrelation `$a_j = \sum_n v_n v_{n+j}$`
//! (Percival and Walden, p. 390): `$\lambda = v^T \rho v = 2W a_0 + 2 \sum_{j \ge 1} a_j
//! \sin(2\pi W j) / (\pi j)$`, and the leakage `$1 - \lambda = v^T (I - \rho) v$` from
//! the complementary kernel (by Slepian eq 13, the concentration of the modulated taper
//! `$(-1)^n v_n$` in the band `$1/2 - W$`), not from `1 - lambda`. Both are sums of terms of
//! order 1, so both are accurate to a few ulps of 1: the leakage keeps its relative accuracy
//! down to about `$10^{-13}$` in `f64` and is noise below that (it falls like
//! `$e^{-2 \pi M W}$`). For multitaper weighting that is ample.
//! [`dpss_leakage_quadrature`] integrates the out-of-band energy instead, a sum of
//! positive terms that stays relatively accurate far below that, at `$O(M^2)$` cost.

use alloc::vec;
use alloc::vec::Vec;

use thermite::math::ScalarMath;
use thermite::prelude::*;

use crate::conv::FftBackend;

/// Which of the two sign conventions fixes the sign of each taper (the eigenproblem
/// leaves it free).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DpssSign {
    /// Percival and Walden (p. 379), as `scipy.signal.windows.dpss`: symmetric tapers
    /// have a positive sum, and antisymmetric tapers start with a positive lobe, taken as the
    /// first sample whose square exceeds `max(1e-7, 1 / M)`.
    #[default]
    PercivalWalden,
    /// Slepian eq 20: `$\sum_n v_n \ge 0$` for symmetric tapers and `$\sum_n (M - 1 - 2n)
    /// v_n \ge 0$` for antisymmetric ones. Agrees with Percival-Walden for the well
    /// concentrated tapers. The two can differ beyond `$k \approx 2MW$`.
    Slepian,
}

/// How [`dpss`] builds the tapers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DpssOptions {
    /// Symmetric tapers of length `M` (filter design, multitaper spectra). Off, the
    /// periodic form: tapers of length `M + 1` with the last sample dropped (as scipy's
    /// `sym=False`). Their energy is then slightly below 1.
    pub symmetric: bool,
    /// The sign convention.
    pub sign: DpssSign,
}

impl Default for DpssOptions {
    fn default() -> Self {
        Self {
            symmetric: true,
            sign: DpssSign::PercivalWalden,
        }
    }
}

/// A set of `count` Slepian tapers of length `len` and their concentrations.
#[derive(Debug, Clone, PartialEq)]
pub struct Dpss<E> {
    /// Taper length `M`.
    pub len: usize,
    /// Number of tapers `K`.
    pub count: usize,
    /// The half bandwidth `W = NW / M'` in cycles per sample, with `M'` the computed
    /// length (`M`, or `M + 1` for periodic tapers).
    pub half_bandwidth: E,
    /// The tapers, taper-major: taper `k` is `tapers[k * len..(k + 1) * len]`. Unit
    /// energy (symmetric form).
    pub tapers: Vec<E>,
    /// `$\lambda_k$`: the fraction of each taper's energy in `$|f| < W$`, in decreasing
    /// order. Empty from [`dpss_tapers`].
    pub concentrations: Vec<E>,
    /// `$1 - \lambda_k$`, computed directly (see the module docs). Absolutely accurate, with
    /// [`dpss_leakage_quadrature`] for relative accuracy.. Empty from [`dpss_tapers`].
    pub leakage: Vec<E>,
}

impl<E> Dpss<E> {
    /// Taper `k`.
    ///
    /// # Panics
    ///
    /// If `k >= count`.
    pub fn taper(&self, k: usize) -> &[E] {
        assert!(k < self.count, "taper index out of range");
        &self.tapers[k * self.len..(k + 1) * self.len]
    }
}

/// The first `count` DPSS of length `len` with time half-bandwidth product `nw` (`W = nw
/// / len`), with their concentrations and leakages from a direct `$O(K M^2)$`
/// autocorrelation. As `scipy.signal.windows.dpss(len, nw, count, sym, norm=2,
/// return_ratios=True)`. For long tapers use [`dpss_fft`].
///
/// # Panics
///
/// If `len == 0`, `count == 0`, `count > len`, or `nw` is not in `(0, len / 2)`.
pub fn dpss<E: FloatElement + ScalarMath>(len: usize, nw: E, count: usize, options: DpssOptions) -> Dpss<E> {
    let (full, m, w) = build(len, nw, count, options);
    let mut a = vec![E::ZERO; m];
    let (lam, leak): (Vec<E>, Vec<E>) = (0..count)
        .map(|k| {
            let v = &full[k * m..(k + 1) * m];
            for (j, aj) in a.iter_mut().enumerate() {
                *aj = dot(&v[..m - j], &v[j..]);
            }
            concentration(&a, nw, m)
        })
        .unzip();
    finish(full, len, m, count, w, lam, leak)
}

/// [`dpss`] with the autocorrelations by FFT, `$O(K M \log M)$`.
///
/// # Panics
///
/// As [`dpss`], and if `fft.len() < 2 M' - 1` (`M' = len`, or `len + 1` for periodic
/// tapers).
pub fn dpss_fft<E: FloatElement + ScalarMath, F: FftBackend<E>>(
    len: usize,
    nw: E,
    count: usize,
    options: DpssOptions,
    fft: &mut F,
) -> Dpss<E> {
    let (full, m, w) = build(len, nw, count, options);
    let n = fft.len();
    assert!(n + 1 >= 2 * m, "FFT too short for the autocorrelation");
    let bins = n / 2 + 1;
    let (mut buf, mut out) = (vec![E::ZERO; n], vec![E::ZERO; n]);
    let (mut re, mut im) = (vec![E::ZERO; bins], vec![E::ZERO; bins]);
    let scale = E::ONE / int::<E>(n);
    let (lam, leak): (Vec<E>, Vec<E>) = (0..count)
        .map(|k| {
            buf[..m].copy_from_slice(&full[k * m..(k + 1) * m]);
            fft.forward(&buf, &mut re, &mut im);
            for (r, i) in re.iter_mut().zip(im.iter_mut()) {
                *r = *r * *r + *i * *i;
                *i = E::ZERO;
            }
            fft.inverse(&re, &im, &mut out);
            for o in &mut out[..m] {
                *o = *o * scale;
            }
            concentration(&out[..m], nw, m)
        })
        .unzip();
    finish(full, len, m, count, w, lam, leak)
}

/// The tapers of [`dpss`] alone (`$O(K M)$` beyond the bisection), with empty
/// `concentrations` and `leakage`.
///
/// # Panics
///
/// As [`dpss`].
pub fn dpss_tapers<E: FloatElement + ScalarMath>(len: usize, nw: E, count: usize, options: DpssOptions) -> Dpss<E> {
    let (full, m, w) = build(len, nw, count, options);
    finish(full, len, m, count, w, Vec::new(), Vec::new())
}

/// `$1 - \lambda_k$` of each stored taper to relative accuracy, as the out-of-band energy
///
/// ```math
/// 1 - \lambda_k = 2 \int_W^{1/2} |V_k(f)|^2\, df, \qquad V_k(f) = \sum_n v^{(k)}_n
/// e^{-2\pi i f n},
/// ```
///
/// by Gauss-Legendre quadrature (exact to rounding: `$|V_k|^2$` is a trigonometric
/// polynomial of degree `M - 1`, and the node count grows with `$\pi M (1/2 - W)$`). The
/// sum has only positive terms, so where [`Dpss::leakage`] (a difference of order-1 lag
/// sums) is accurate only to a few ulps of 1, this keeps a relative error of about
/// `$\varepsilon \sqrt{M / (1 - \lambda_k)} + 4\pi M^2 \varepsilon$`: in `f64`, a
/// relative `$10^{-3}$` near `$1 - \lambda = 10^{-25}$` at `M = 64`. (The second term
/// comes from snapping each node to a multiple of `$2^{\lceil \log_2 2M \rceil}
/// \varepsilon$`, which makes every phase `$f (2n - M + 1)$` exact.) In `f32` that second
/// term is large, so use [`Dpss::leakage`] there. The quadratic form is well conditioned in
/// the taper: an error `$\delta v$` changes it by `$2 (1 - \lambda) v \cdot \delta v +
/// O(|\delta v|^2)$`. For periodic tapers ([`DpssOptions::symmetric`] off) this is the
/// leakage of the stored, truncated taper, not of the `M + 1` taper whose concentrations
/// [`dpss`] reports. Cost `$O(K M Q)$` multiply-adds plus `$2 M Q$` sines for `$Q
/// \approx 1.2 M$` nodes.
pub fn dpss_leakage_quadrature<E: FloatElement + ScalarMath>(dpss: &Dpss<E>) -> Vec<E> {
    let (m, k, w) = (dpss.len, dpss.count, dpss.half_bandwidth);
    let span = E::FRAC_1_2 - w;
    let half = span * E::FRAC_1_2;
    let mid = w + half;
    // Frequency of e^{i omega t} on the mapped interval: pi (M - 1)(1/2 - W).
    let omega = E::PI * int::<E>(m.saturating_sub(1)) * span;
    let target = omega * E::from_ratio(3, 4) + int::<E>(24);
    let mut q = 24usize;
    while int::<E>(q) < target {
        q += 1;
    }
    let (t, wt) = super::multitaper::gauss_legendre::<E>(q);
    let snap = int::<E>((2 * m).next_power_of_two());
    let n1 = m as thermite::LargeInt - 1;
    let mut acc = vec![E::ZERO; k];
    let (mut re, mut im) = (vec![E::ZERO; k], vec![E::ZERO; k]);
    for (&ti, &wi) in t.iter().zip(&wt) {
        // (x + 2^e) - 2^e rounds x to a multiple of 2^e eps.
        let f = (mid + half * ti + snap) - snap;
        re.fill(E::ZERO);
        im.fill(E::ZERO);
        for s in 0..m {
            let a = f * E::from_int(2 * s as thermite::LargeInt - n1);
            let (sn, cs) = (a.scalar_sin_pi(), a.scalar_cos_pi());
            for j in 0..k {
                let v = dpss.tapers[j * m + s];
                re[j] = re[j] + v * cs;
                im[j] = im[j] + v * sn;
            }
        }
        for j in 0..k {
            acc[j] = acc[j] + wi * (re[j] * re[j] + im[j] * im[j]);
        }
    }
    // 2 * half-length * sum
    acc.iter().map(|&a| a * span).collect()
}

/// Tapers of the computed length `m`, sign fixed, as `(tapers, m, W)`.
fn build<E: FloatElement + ScalarMath>(len: usize, nw: E, count: usize, options: DpssOptions) -> (Vec<E>, usize, E) {
    assert!(len > 0, "taper length must be positive");
    assert!(count > 0 && count <= len, "need 0 < count <= len");
    assert!(nw > E::ZERO && nw + nw < int(len), "need 0 < nw < len / 2");
    let m = if options.symmetric { len } else { len + 1 };
    let w = nw / int::<E>(m);
    if m == 1 {
        return (vec![E::ONE], m, w);
    }
    let c = (w + w).scalar_cos_pi();
    let diag = |t: usize| {
        let q = E::from_int(m as thermite::LargeInt - 1 - 2 * t as thermite::LargeInt);
        q * q * c * E::FRAC_1_4
    };
    // Coupling between samples t - 1 and t.
    let off = |t: usize| int::<E>(t) * int::<E>(m - t) * E::FRAC_1_2;
    let h = m / 2;
    let odd_len = !m.is_multiple_of(2);
    // Symmetric half: samples 0..h (plus the centre for odd m, scaled by sqrt 2 so the
    // reduced matrix stays symmetric). Antisymmetric half: samples 0..h.
    let mut sd: Vec<E> = (0..h).map(diag).collect();
    let mut so: Vec<E> = (1..h).map(off).collect();
    let mut ad = sd.clone();
    let ao = so.clone();
    if odd_len {
        sd.push(diag(h));
        so.push(off(h) * E::SQRT_2);
    } else {
        sd[h - 1] = sd[h - 1] + off(h);
        ad[h - 1] = ad[h - 1] - off(h);
    }
    let even = eigh_tridiagonal_top(&sd, &so, count.div_ceil(2));
    let odd = if count > 1 { eigh_tridiagonal_top(&ad, &ao, count / 2) } else { TridiagonalEigen { values: Vec::new(), vectors: Vec::new() } };

    let mut full = vec![E::ZERO; count * m];
    for k in 0..count {
        let v = &mut full[k * m..(k + 1) * m];
        let (half, sign) = if k.is_multiple_of(2) {
            (&even.vectors[(k / 2) * sd.len()..(k / 2 + 1) * sd.len()], E::ONE)
        } else {
            (&odd.vectors[(k / 2) * ad.len()..(k / 2 + 1) * ad.len()], -E::ONE)
        };
        for t in 0..h {
            let x = half[t] * E::FRAC_1_SQRT_2;
            v[t] = x;
            v[m - 1 - t] = sign * x;
        }
        if odd_len && k.is_multiple_of(2) {
            v[h] = half[h];
        }
        if flip(v, k, m, options.sign) {
            for x in v.iter_mut() {
                *x = -*x;
            }
        }
    }
    (full, m, w)
}

/// Whether taper `k` must change sign under `sign`.
fn flip<E: FloatElement>(v: &[E], k: usize, m: usize, sign: DpssSign) -> bool {
    let h = m / 2;
    if k.is_multiple_of(2) {
        let mut s = E::ZERO;
        for t in 0..h {
            s = s + (v[t] + v[m - 1 - t]);
        }
        if !m.is_multiple_of(2) {
            s = s + v[h];
        }
        return s < E::ZERO;
    }
    match sign {
        DpssSign::PercivalWalden => {
            let floor = E::from_ratio(1, 10_000_000);
            let inv = E::ONE / int::<E>(m);
            let thresh = if inv > floor { inv } else { floor };
            v.iter().find(|&&x| x * x > thresh).is_some_and(|&x| x < E::ZERO)
        }
        DpssSign::Slepian => {
            // sum (m - 1 - 2t) v_t over antisymmetric v: twice the first half.
            let mut s = E::ZERO;
            for (t, &x) in v[..h].iter().enumerate() {
                s = s + E::from_int(m as thermite::LargeInt - 1 - 2 * t as thermite::LargeInt) * x;
            }
            s < E::ZERO
        }
    }
}

/// `(lambda, 1 - lambda)` from the autocorrelation `a` (lags `0..m`).
fn concentration<E: FloatElement + ScalarMath>(a: &[E], nw: E, m: usize) -> (E, E) {
    let mm = int::<E>(m);
    let two_w = (nw + nw) / mm;
    // sum_{j >= 1} a_j sin(2 pi W j) / (pi j)
    let mut s = E::ZERO;
    for (j, &aj) in a.iter().enumerate().skip(1) {
        let arg = nw * int::<E>(2 * j) / mm;
        s = s + aj * arg.scalar_sin_pi() / (E::PI * int::<E>(j));
    }
    let lam = two_w * a[0] + s + s;
    let leak = (mm - nw - nw) / mm * a[0] - (s + s);
    (clamp01(lam), clamp01(leak))
}

fn finish<E: FloatElement>(full: Vec<E>, len: usize, m: usize, count: usize, w: E, lam: Vec<E>, leak: Vec<E>) -> Dpss<E> {
    let tapers = if m == len {
        full
    } else {
        let mut t = Vec::with_capacity(count * len);
        for k in 0..count {
            t.extend_from_slice(&full[k * m..k * m + len]);
        }
        t
    };
    Dpss {
        len,
        count,
        half_bandwidth: w,
        tapers,
        concentrations: lam,
        leakage: leak,
    }
}

/// The largest eigenpairs of a symmetric tridiagonal matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct TridiagonalEigen<E> {
    /// Eigenvalues in decreasing order.
    pub values: Vec<E>,
    /// Unit eigenvectors, one row of `n` per eigenvalue (`vectors[i * n..(i + 1) * n]`),
    /// sign unspecified.
    pub vectors: Vec<E>,
}

/// The `count` largest eigenvalues and their eigenvectors of the symmetric tridiagonal
/// matrix with diagonal `diag` (`n` entries) and off-diagonal `off` (`n - 1` entries,
/// `off[i]` couples rows `i` and `i + 1`).
///
/// Eigenvalues by bisection on the Sturm sequence count (Barth, Martin and Wilkinson
/// 1967) to a relative width of `$\varepsilon$`, eigenvectors by three steps of inverse
/// iteration with the shifted matrix factored once by Gaussian elimination with partial
/// pivoting (Wilkinson 1965, chapter 5), each vector reorthogonalized against those
/// already found (which guards clustered eigenvalues). An eigenvalue is accurate to
/// about `$\varepsilon \|T\|$`, a vector to about `$\varepsilon \|T\| / \mathrm{gap}$`.
/// Cost `$O(n)$` per bisection step and per iteration, plus `$O(n\,\mathrm{count}^2)$`
/// for the reorthogonalization.
///
/// # Panics
///
/// If `diag` is empty, `off.len() + 1 != diag.len()`, or `count > diag.len()`.
pub fn eigh_tridiagonal_top<E: FloatElement + ScalarMath>(diag: &[E], off: &[E], count: usize) -> TridiagonalEigen<E> {
    let n = diag.len();
    assert!(n > 0 && off.len() + 1 == n, "need n diagonal and n - 1 off-diagonal entries");
    assert!(count <= n, "count exceeds the matrix size");
    if count == 0 {
        return TridiagonalEigen { values: Vec::new(), vectors: Vec::new() };
    }
    let off2: Vec<E> = off.iter().map(|&b| b * b).collect();
    // Gershgorin interval and the infinity norm.
    let (mut lo, mut hi, mut norm) = (diag[0], diag[0], E::ZERO);
    for i in 0..n {
        let r = if i > 0 { abs(off[i - 1]) } else { E::ZERO } + if i + 1 < n { abs(off[i]) } else { E::ZERO };
        lo = min(lo, diag[i] - r);
        hi = max(hi, diag[i] + r);
        norm = max(norm, abs(diag[i]) + r);
    }
    if norm == E::ZERO {
        norm = E::ONE;
    }
    let eps = E::EPSILON;
    // Split at negligible couplings (e^2 <= eps^2 |d_i d_{i+1}|, plus an
    // absolute eps ||T||): across a split the blocks' eigenvalues can coincide, and
    // inverse iteration at one shift cannot separate a two-dimensional null space.
    let negligible = |i: usize| {
        let e = abs(off[i]);
        e <= eps * norm || e * e <= eps * eps * abs(diag[i] * diag[i + 1])
    };
    if (0..n - 1).any(negligible) {
        let mut cand: Vec<(E, usize, usize)> = Vec::new();
        let mut blocks: Vec<(usize, TridiagonalEigen<E>)> = Vec::new();
        let mut start = 0;
        for end in 1..=n {
            if end == n || negligible(end - 1) {
                let len = end - start;
                let zeros = vec![E::ZERO; len - 1];
                let sub = if len > 1 { &off[start..end - 1] } else { &zeros[..] };
                let r = eigh_tridiagonal_top(&diag[start..end], sub, count.min(len));
                for (j, &v) in r.values.iter().enumerate() {
                    cand.push((v, blocks.len(), j));
                }
                blocks.push((start, r));
                start = end;
            }
        }
        cand.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(core::cmp::Ordering::Equal));
        let mut values = Vec::with_capacity(count);
        let mut vectors = vec![E::ZERO; count * n];
        for (i, &(v, b, j)) in cand.iter().take(count).enumerate() {
            values.push(v);
            let (s, r) = (&blocks[b].0, &blocks[b].1);
            let len = r.vectors.len() / r.values.len();
            vectors[i * n + s..i * n + s + len].copy_from_slice(&r.vectors[j * len..(j + 1) * len]);
        }
        return TridiagonalEigen { values, vectors };
    }
    let pivmin = eps * eps * norm;
    let slack = eps * norm * int::<E>(4);
    lo = lo - slack;
    hi = hi + slack;
    let tiny = eps * norm;

    let mut values = Vec::with_capacity(count);
    let mut vectors = vec![E::ZERO; count * n];
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut shift_prev = E::ZERO;
    let (mut u0, mut u1, mut u2, mut l) = (vec![E::ZERO; n], vec![E::ZERO; n], vec![E::ZERO; n], vec![E::ZERO; n]);
    let mut swap = vec![false; n];
    let mut x = vec![E::ZERO; n];
    for i in 0..count {
        // Ascending index of the i-th largest eigenvalue.
        let idx = n - 1 - i;
        let (mut a, mut b) = (lo, hi);
        for _ in 0..256 {
            if b - a <= eps * (abs(a) + abs(b)) + pivmin {
                break;
            }
            let mid = (a + b) * E::FRAC_1_2;
            if mid <= a || mid >= b {
                break;
            }
            if sturm_count(diag, &off2, mid, pivmin) <= idx {
                a = mid;
            } else {
                b = mid;
            }
        }
        let theta = (a + b) * E::FRAC_1_2;
        values.push(theta);
        // Clustered values: keep the shifts at least 10 eps ||T|| apart
        // so each factorization favours its own vector.
        let pertol = int::<E>(10) * eps * norm;
        let shift = if i > 0 && shift_prev - theta < pertol { shift_prev - pertol } else { theta };
        shift_prev = shift;

        factor(diag, off, shift, tiny, &mut u0, &mut u1, &mut u2, &mut l, &mut swap);
        for xi in x.iter_mut() {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            let r = ((seed >> 40) % 2001) as thermite::LargeInt - 1000;
            *xi = E::from_int(r) / int::<E>(1000);
        }
        let (done, rest) = vectors.split_at_mut(i * n);
        for _ in 0..4 {
            orthogonalize(&mut x, done, n);
            normalize(&mut x);
            solve(&u0, &u1, &u2, &l, &swap, &mut x);
            normalize(&mut x);
            // Rounding in the solve re-amplifies earlier vectors of a cluster.
            orthogonalize(&mut x, done, n);
            normalize(&mut x);
        }
        orthogonalize(&mut x, done, n);
        normalize(&mut x);
        rest[..n].copy_from_slice(&x);
    }
    TridiagonalEigen { values, vectors }
}

/// Number of eigenvalues below `x` (Sturm sequence of the LDL^T pivots).
#[thermite::no_panic]
fn sturm_count<E: FloatElement>(diag: &[E], off2: &[E], x: E, pivmin: E) -> usize {
    let mut count = 0;
    let mut q = diag[0] - x;
    if abs(q) <= pivmin {
        q = -pivmin;
    }
    if q <= E::ZERO {
        count += 1;
    }
    for i in 1..diag.len() {
        q = diag[i] - x - off2[i - 1] / q;
        if abs(q) <= pivmin {
            q = -pivmin;
        }
        if q <= E::ZERO {
            count += 1;
        }
    }
    count
}

/// LU with partial pivoting of `T - theta I`: upper factor rows `(u0, u1, u2)`,
/// multipliers `l`, and whether rows `i` and `i + 1` were swapped. Pivots below `tiny`
/// in magnitude are replaced by `tiny`.
#[allow(clippy::too_many_arguments)]
fn factor<E: FloatElement>(
    diag: &[E],
    off: &[E],
    theta: E,
    tiny: E,
    u0: &mut [E],
    u1: &mut [E],
    u2: &mut [E],
    l: &mut [E],
    swap: &mut [bool],
) {
    let n = diag.len();
    let guard = |p: E| if abs(p) < tiny { if p < E::ZERO { -tiny } else { tiny } } else { p };
    let mut d = diag[0] - theta;
    let mut e = if n > 1 { off[0] } else { E::ZERO };
    for i in 0..n - 1 {
        let sub = off[i];
        let dn = diag[i + 1] - theta;
        let en = if i + 2 < n { off[i + 1] } else { E::ZERO };
        if abs(d) >= abs(sub) {
            let p = guard(d);
            let m = sub / p;
            (u0[i], u1[i], u2[i], l[i], swap[i]) = (p, e, E::ZERO, m, false);
            d = dn - m * e;
            e = en;
        } else {
            let m = d / sub;
            (u0[i], u1[i], u2[i], l[i], swap[i]) = (sub, dn, en, m, true);
            d = e - m * dn;
            e = -(m * en);
        }
    }
    u0[n - 1] = guard(d);
}

/// Solves with the factors of [`factor`], in place.
fn solve<E: FloatElement>(u0: &[E], u1: &[E], u2: &[E], l: &[E], swap: &[bool], x: &mut [E]) {
    let n = x.len();
    for i in 0..n - 1 {
        if swap[i] {
            x.swap(i, i + 1);
        }
        x[i + 1] = x[i + 1] - l[i] * x[i];
    }
    x[n - 1] = x[n - 1] / u0[n - 1];
    if n > 1 {
        x[n - 2] = (x[n - 2] - u1[n - 2] * x[n - 1]) / u0[n - 2];
    }
    for i in (0..n.saturating_sub(2)).rev() {
        x[i] = (x[i] - u1[i] * x[i + 1] - u2[i] * x[i + 2]) / u0[i];
    }
}

/// Removes from `x` its components along the unit rows of `done`.
fn orthogonalize<E: FloatElement>(x: &mut [E], done: &[E], n: usize) {
    for u in done.chunks_exact(n) {
        let p = dot(x, u);
        for (xi, &ui) in x.iter_mut().zip(u) {
            *xi = *xi - p * ui;
        }
    }
}

/// Scales `x` to unit 2-norm (rescaling first, so a huge inverse-iteration growth cannot
/// overflow the sum of squares).
#[thermite::no_panic]
fn normalize<E: FloatElement + ScalarMath>(x: &mut [E]) {
    let big = x.iter().fold(E::ZERO, |m, &v| max(m, abs(v)));
    if big == E::ZERO {
        return;
    }
    for v in x.iter_mut() {
        *v = *v / big;
    }
    let s = E::ONE / dot(x, x).scalar_sqrt();
    for v in x.iter_mut() {
        *v = *v * s;
    }
}

/// Dot product with four accumulators.
fn dot<E: FloatElement>(a: &[E], b: &[E]) -> E {
    let (ac, ar) = a.as_chunks::<4>();
    let (bc, br) = b[..a.len()].as_chunks::<4>();
    let mut s = [E::ZERO; 4];
    for (x, y) in ac.iter().zip(bc) {
        for i in 0..4 {
            s[i] = s[i] + x[i] * y[i];
        }
    }
    let mut t = (s[0] + s[1]) + (s[2] + s[3]);
    for (&x, &y) in ar.iter().zip(br) {
        t = t + x * y;
    }
    t
}

#[thermite::no_panic]
fn clamp01<E: FloatElement>(x: E) -> E {
    if x < E::ZERO {
        E::ZERO
    } else if x > E::ONE {
        E::ONE
    } else {
        x
    }
}

#[thermite::no_panic]
fn int<E: FloatElement>(n: usize) -> E {
    E::from_int(n as thermite::LargeInt)
}

#[thermite::no_panic]
fn abs<E: FloatElement>(x: E) -> E {
    if x < E::ZERO { -x } else { x }
}

#[thermite::no_panic]
fn max<E: FloatElement>(a: E, b: E) -> E {
    if b > a { b } else { a }
}

#[thermite::no_panic]
fn min<E: FloatElement>(a: E, b: E) -> E {
    if b < a { b } else { a }
}
