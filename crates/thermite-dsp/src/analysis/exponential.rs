//! Parametric estimation of damped complex exponentials (line spectra) in a real
//! signal: Prony's method, the matrix pencil, ESPRIT and root-MUSIC.
//!
//! Every estimator fits the model
//!
//! ```math
//! x_n = \sum_k h_k z_k^n, \qquad n = 0, \dots, N - 1,
//! ```
//!
//! with poles `$z_k$` and complex amplitudes `$h_k$`. The signal is real, so complex
//! poles come in conjugate pairs with conjugate amplitudes, and a real sinusoid of
//! frequency `f` is two poles `$e^{\pm 2\pi i f}$`: ask for two exponentials per
//! sinusoid.

use alloc::vec;
use alloc::vec::Vec;

use thermite::math::ScalarMath;
use thermite::prelude::*;
use thermite_complex::{Complex, RealValue};

use super::linalg::{NoConvergence, abs, cabs, eigvals, lstsq};
use super::roots::poly_roots;
use super::subspace::eigh_top;
use super::svd::svd;

/// One term `$h z^n$` of an exponential model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Exponential<E> {
    /// The pole `z`.
    pub pole: Complex<E>,
    /// The complex amplitude `h` (the value of the term at `n = 0`).
    pub amplitude: Complex<E>,
}

#[thermite::no_panic_all]
impl<E: FloatElement + ScalarMath + RealValue> Exponential<E> {
    /// The frequency in cycles per sample, `$\arg z / 2\pi$`, in `[-1/2, 1/2]`.
    pub fn frequency(&self) -> E {
        self.pole.im.scalar_atan2(self.pole.re) / (E::PI + E::PI)
    }

    /// The damping per sample, `$\ln |z|$` (negative for a decaying term).
    pub fn damping(&self) -> E {
        cabs(self.pole).scalar_ln()
    }
}

/// The linear prediction equations Prony's method solves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Prony {
    /// Forward prediction only, the least-squares (covariance) Prony method, right for
    /// damped exponentials.
    #[default]
    LeastSquares,
    /// Forward and backward prediction with one set of coefficients, Marple's modified
    /// covariance method. Less noise-sensitive for undamped sinusoids (poles on the unit
    /// circle, whose prediction polynomial is palindromic), biased for damped ones.
    ModifiedCovariance,
}

/// The `count` exponentials of the real signal `x` by Prony's method (G. R. de Prony,
/// 1795; least-squares form from S. M. Kay and S. L. Marple, "Spectrum analysis - a
/// modern perspective", Proc. IEEE 69(11), 1981; modified covariance from S. L. Marple,
/// "A new autoregressive spectrum analysis algorithm", IEEE Trans. ASSP 28(4), 1980): the
/// prediction coefficients `$a$` minimizing `$\sum_n |x_n + \sum_{k=1}^{p} a_k
/// x_{n-k}|^2$` (and the backward errors, for [`Prony::ModifiedCovariance`]), the poles as
/// the roots of `$z^p + a_1 z^{p-1} + \dots + a_p$` ([`poly_roots`]), and the amplitudes
/// by [`exponential_amplitudes`]. Exact (to rounding) on noiseless data. With noise,
/// prefer [`matrix_pencil`] or [`esprit`].
///
/// Results are sorted by increasing frequency.
///
/// # Panics
///
/// If `count == 0` or `x.len() < 2 count`.
pub fn prony<E: FloatElement + ScalarMath + RealValue>(x: &[E], count: usize, method: Prony) -> Vec<Exponential<E>> {
    let n = x.len();
    let p = count;
    assert!(p > 0 && n >= 2 * p, "need count > 0 and at least 2 count samples");
    let rows = n - p;
    let total = match method {
        Prony::LeastSquares => rows,
        Prony::ModifiedCovariance => 2 * rows,
    };
    let mut a = vec![E::ZERO; total * p];
    let mut b = vec![E::ZERO; total];
    for r in 0..rows {
        // Forward: x[p + r] = -sum_k a_k x[p + r - k].
        for k in 0..p {
            a[r * p + k] = x[p + r - 1 - k];
        }
        b[r] = -x[p + r];
    }
    if method == Prony::ModifiedCovariance {
        for r in 0..rows {
            // Backward: x[r] = -sum_k a_k x[r + k].
            for k in 0..p {
                a[(rows + r) * p + k] = x[r + 1 + k];
            }
            b[rows + r] = -x[r];
        }
    }
    let coef = lstsq(&a, total, p, &b, 1);
    let mut poly = Vec::with_capacity(p + 1);
    poly.push(E::ONE);
    poly.extend_from_slice(&coef);
    finish(x, poly_roots(&poly))
}

/// The `count` exponentials of the real signal `x` by the matrix pencil method (Y. Hua
/// and T. K. Sarkar, "Matrix pencil method for estimating parameters of exponentially
/// damped/undamped sinusoids in noise", IEEE Trans. ASSP 38(5), 1990), with pencil
/// parameter `pencil` (`L`, between `N/3` and `N/2` least noise-sensitive): the
/// `count` principal right singular vectors `V` of the Hankel matrix `$Y_{ij} =
/// x_{i+j}$` (`$(N - L) \times (L + 1)$`), by [`svd`], and the poles as the eigenvalues
/// of `$V_1^{+} V_2$` ([`eigvals`]), `$V_1$` and `$V_2$` being `V` without its last and
/// first rows. Amplitudes by [`exponential_amplitudes`]. Exact (to rounding) on noiseless
/// data, and the SVD truncation filters noise, so it handles damped exponentials in noise
/// well. A pole's error on noiseless data grows like `$\varepsilon \sigma_1 / \sigma_M$`
/// in the singular values of `Y`.
///
/// Results are sorted by increasing frequency.
///
/// # Errors
///
/// [`NoConvergence`] from [`eigvals`].
///
/// # Panics
///
/// If `count == 0`, `pencil < count` or `x.len() < pencil + count`.
pub fn matrix_pencil<E: FloatElement + ScalarMath + RealValue>(
    x: &[E],
    count: usize,
    pencil: usize,
) -> Result<Vec<Exponential<E>>, NoConvergence> {
    let n = x.len();
    let (l, m) = (pencil, count);
    assert!(m > 0 && l >= m && n >= l + m, "need 0 < count <= pencil and len >= pencil + count");
    let rows = n - l;
    let cols = l + 1;
    // Hankel Y (rows x cols), Y_ij = x[i + j], and its right singular vectors.
    let mut y = vec![E::ZERO; rows * cols];
    for i in 0..rows {
        y[i * cols..(i + 1) * cols].copy_from_slice(&x[i..i + cols]);
    }
    let dec = svd(&y, rows, cols);
    let k = dec.s.len();
    // V1 (L x M) and V2 (L x M), row-major, from the first M columns of V.
    let mut v1 = vec![E::ZERO; l * m];
    let mut v2 = vec![E::ZERO; l * m];
    for c in 0..m {
        for i in 0..l {
            v1[i * m + c] = dec.v[i * k + c];
            v2[i * m + c] = dec.v[(i + 1) * k + c];
        }
    }
    let psi = lstsq(&v1, l, m, &v2, m);
    Ok(finish(x, eigvals(&psi, m)?))
}

/// How ESPRIT solves the rotational invariance equation `$S_1 \Psi \approx S_2$`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Esprit {
    /// Ordinary least squares, `$\Psi = S_1^{+} S_2$`.
    LeastSquares,
    /// Total least squares (errors in both `$S_1$` and `$S_2$`): with `$E$` the right
    /// singular vectors of `$[S_1\ S_2]$` partitioned into `$d \times d$` blocks, `$\Psi =
    /// -E_{12} E_{22}^{-1}$`.
    #[default]
    TotalLeastSquares,
}

/// The `count` exponentials of the real signal `x` by ESPRIT (R. Roy and T. Kailath,
/// "ESPRIT - estimation of signal parameters via rotational invariance techniques", IEEE
/// Trans. ASSP 37(7), 1989): from the `order x order` covariance of overlapping
/// snapshots, forward-backward averaged as in [`music`](super::music), the
/// `count`-dimensional signal subspace `S` (the largest eigenvectors, [`eigh_top`]). With
/// `$S_1$`, `$S_2$` the rows of `S` without the last and the first, the poles are the
/// eigenvalues of the `$\Psi$` that solves `$S_1 \Psi \approx S_2$` (by `method`).
/// Amplitudes by [`exponential_amplitudes`].
///
/// Forward-backward averaging assumes undamped sinusoids: the poles land on or near the
/// unit circle. Exact (to rounding) for noiseless sums of real sinusoids.
///
/// Results are sorted by increasing frequency.
///
/// # Errors
///
/// [`NoConvergence`] from [`eigvals`].
///
/// # Panics
///
/// If `count == 0`, `order <= count` or `x.len() < order`.
pub fn esprit<E: FloatElement + ScalarMath + RealValue>(
    x: &[E],
    order: usize,
    count: usize,
    method: Esprit,
) -> Result<Vec<Exponential<E>>, NoConvergence> {
    let (m, d) = (order, count);
    assert!(d > 0 && m > d && x.len() >= m, "need 0 < count < order <= len");
    let fb = fb_covariance(x, m);
    let (_, vecs) = eigh_top(&fb, m, d);
    let rows = m - 1;
    let mut s1 = vec![E::ZERO; rows * d];
    let mut s2 = vec![E::ZERO; rows * d];
    for k in 0..d {
        let v = &vecs[k * m..(k + 1) * m];
        for i in 0..rows {
            s1[i * d + k] = v[i];
            s2[i * d + k] = v[i + 1];
        }
    }
    let psi = match method {
        Esprit::LeastSquares => lstsq(&s1, rows, d, &s2, d),
        Esprit::TotalLeastSquares => {
            let w = 2 * d;
            let col = |c: usize, i: usize| if c < d { s1[i * d + c] } else { s2[i * d + c - d] };
            // E: the right singular vectors of [S1 S2], decreasing; ev[c * w + r] = E[r][c].
            let ev: Vec<E> = if rows >= w {
                let mut st = vec![E::ZERO; rows * w];
                for i in 0..rows {
                    for c in 0..w {
                        st[i * w + c] = col(c, i);
                    }
                }
                let dec = svd(&st, rows, w);
                (0..w * w).map(|t| dec.v[(t % w) * w + t / w]).collect()
            } else {
                // Fewer rows than columns: the null-space vectors are missing from a thin
                // SVD, so use the eigenvectors of C = [S1 S2]^T [S1 S2] (lower triangle).
                let mut c = vec![E::ZERO; w * w];
                for a in 0..w {
                    for b in 0..=a {
                        let mut s = E::ZERO;
                        for i in 0..rows {
                            s = col(a, i).mul_add(col(b, i), s);
                        }
                        c[a * w + b] = s;
                    }
                }
                eigh_top(&c, w, w).1
            };
            // Psi = -E12 E22^{-1}: solve E22^T Psi^T = -E12^T.
            let mut e22t = vec![E::ZERO; d * d];
            let mut e12t = vec![E::ZERO; d * d];
            for i in 0..d {
                for j in 0..d {
                    // (E22^T)[i][j] = E22[j][i] = E[d + j][d + i].
                    e22t[i * d + j] = ev[(d + i) * w + d + j];
                    // (-E12^T)[i][j] = -E12[j][i] = -E[j][d + i].
                    e12t[i * d + j] = -ev[(d + i) * w + j];
                }
            }
            let psit = lstsq(&e22t, d, d, &e12t, d);
            let mut psi = vec![E::ZERO; d * d];
            for i in 0..d {
                for j in 0..d {
                    psi[i * d + j] = psit[j * d + i];
                }
            }
            psi
        }
    };
    Ok(finish(x, eigvals(&psi, d)?))
}

/// The `count` sinusoidal poles of the real signal `x` by root-MUSIC (A. J. Barabell,
/// "Improving the resolution performance of eigenstructure-based direction-finding
/// algorithms", Proc. ICASSP 1983): with `S` the signal subspace of the forward-backward
/// covariance of `order x order` (as in [`esprit`]), the roots of
///
/// ```math
/// D(z) = z^{m-1} \sum_{i,j} (I - S S^T)_{ij} z^{j - i},
/// ```
///
/// whose roots come in pairs `$z$`, `$1/\bar z$` (the coefficients are palindromic): each
/// pair is represented by `$z$` averaged with the reflection of its partner, and the
/// `count` representatives nearest the unit circle (conjugates kept together) are the
/// poles. They are projected onto the unit circle (root-MUSIC models undamped
/// sinusoids) before the amplitudes are fitted by [`exponential_amplitudes`].
///
/// On noiseless data the noise subspace is exact and every signal root of `D` is double
/// (`z` and `$1/\bar z$` coincide), and rounding splits it by about
/// `$\sqrt{\varepsilon}$`. The pair's midpoint cancels the split to first order, so the
/// frequency is usually far more accurate than that, but only `$\sqrt{\varepsilon}$` is
/// guaranteed. With noise the accuracy is set by the noise.
///
/// Results are sorted by increasing frequency.
///
/// # Panics
///
/// If `count == 0`, `order <= count` or `x.len() < order`.
pub fn root_music<E: FloatElement + ScalarMath + RealValue>(x: &[E], order: usize, count: usize) -> Vec<Exponential<E>> {
    let (m, d) = (order, count);
    assert!(d > 0 && m > d && x.len() >= m, "need 0 < count < order <= len");
    let fb = fb_covariance(x, m);
    let (_, vecs) = eigh_top(&fb, m, d);
    // coef[k] for z^k, k = j - i + m - 1, highest power first: index 2m - 2 - k.
    let deg = 2 * m - 2;
    let mut poly = vec![E::ZERO; deg + 1];
    for i in 0..m {
        for j in 0..m {
            let mut pij = E::ZERO;
            for q in 0..d {
                pij = vecs[q * m + i].mul_add(vecs[q * m + j], pij);
            }
            let cij = if i == j { E::ONE - pij } else { -pij };
            let k = j + m - 1 - i;
            poly[deg - k] = poly[deg - k] + cij;
        }
    }
    finish(x, music_poles(&poly_roots(&poly), d, true))
}

/// The root-MUSIC poles from the roots of `D`: `d` of them, on the unit circle, kept in
/// conjugate pairs when `real`.
pub(super) fn music_poles<E: FloatElement + ScalarMath + RealValue>(
    roots: &[Complex<E>],
    d: usize,
    real: bool,
) -> Vec<Complex<E>> {
    let off_circle = |z: Complex<E>| abs(E::ONE - cabs(z));
    let by_distance = |a: &Complex<E>, b: &Complex<E>| {
        off_circle(*a).partial_cmp(&off_circle(*b)).unwrap_or(core::cmp::Ordering::Equal)
    };
    // D's coefficients are palindromic, so its roots come in pairs z, 1 / conj(z): pair
    // each root (nearest the circle first) with the root nearest its reflection, and
    // represent the pair by the mean of z and the reflection of its partner. A double root
    // on the circle that rounding split along the circle becomes the midpoint of its two
    // halves rather than two separate estimates.
    let mut order: Vec<usize> = (0..roots.len()).collect();
    order.sort_by(|&i, &j| by_distance(&roots[i], &roots[j]));
    let mut used = vec![false; roots.len()];
    let mut reps: Vec<Complex<E>> = Vec::new();
    for &i in &order {
        if used[i] {
            continue;
        }
        used[i] = true;
        let z = roots[i];
        let r2 = z.re * z.re + z.im * z.im;
        let target = Complex::new(z.re / r2, z.im / r2);
        let partner = (0..roots.len())
            .filter(|&j| !used[j])
            .min_by(|&a, &b| cabs(roots[a] - target).partial_cmp(&cabs(roots[b] - target)).unwrap_or(core::cmp::Ordering::Equal));
        let rep = match partner {
            Some(j) => {
                used[j] = true;
                let w = roots[j];
                let w2 = w.re * w.re + w.im * w.im;
                (z + Complex::new(w.re / w2, w.im / w2)) * E::FRAC_1_2
            }
            None => z,
        };
        reps.push(rep);
    }
    // The d representatives nearest the circle, for real data conjugate pairs together
    // (upper half-plane representatives stand for their pair).
    let mut cand: Vec<Complex<E>> = reps.into_iter().filter(|z| !real || z.im >= E::ZERO).collect();
    cand.sort_by(by_distance);
    let mut poles: Vec<Complex<E>> = Vec::with_capacity(d);
    for z in cand {
        let r = cabs(z);
        let u = Complex::new(z.re / r, z.im / r);
        if !real {
            poles.push(u);
        } else if z.im == E::ZERO {
            poles.push(Complex::new(u.re, E::ZERO));
        } else if poles.len() + 2 <= d {
            poles.push(u);
            poles.push(u.conj());
        }
        if poles.len() == d {
            break;
        }
    }
    poles
}

/// The least-squares amplitudes `h` of the model `$x_n = \sum_k h_k z_k^n$` for the
/// real signal `x` and the given poles, in the same order. A complex pole whose exact
/// conjugate is also listed shares one real pair of unknowns with it (the two
/// amplitudes come out conjugate), so a conjugate-symmetric pole set gives a real model.
/// Solved by Householder QR ([`lstsq`]) on the real basis `$\Re z^n$`, `$\Im z^n$`.
///
/// # Panics
///
/// If `x.len()` is smaller than the number of real unknowns.
pub fn exponential_amplitudes<E: FloatElement + ScalarMath + RealValue>(x: &[E], poles: &[Complex<E>]) -> Vec<Complex<E>> {
    let n = x.len();
    // Each column: (pole index, Re or Im part, partner index).
    let mut cols: Vec<(usize, bool)> = Vec::new();
    let mut partner: Vec<Option<usize>> = vec![None; poles.len()];
    for (i, z) in poles.iter().enumerate() {
        if z.im == E::ZERO {
            cols.push((i, false));
            continue;
        }
        if partner[i].is_some() {
            continue;
        }
        let j = (0..poles.len()).find(|&j| j != i && partner[j].is_none() && poles[j].re == z.re && poles[j].im == -z.im);
        if let Some(j) = j {
            partner[i] = Some(j);
            partner[j] = Some(i);
        }
        cols.push((i, false));
        cols.push((i, true));
    }
    let k = cols.len();
    assert!(n >= k, "need at least as many samples as real unknowns");
    let mut a = vec![E::ZERO; n * k];
    for (c, &(i, imag)) in cols.iter().enumerate() {
        let z = poles[i];
        let mut w = Complex::new(E::ONE, E::ZERO);
        for r in 0..n {
            a[r * k + c] = if imag { w.im } else { w.re };
            w *= z;
        }
    }
    let sol = lstsq(&a, n, k, x, 1);
    let mut h = vec![Complex::new(E::ZERO, E::ZERO); poles.len()];
    let mut c = 0;
    while c < k {
        let (i, _) = cols[c];
        if poles[i].im == E::ZERO {
            h[i] = Complex::new(sol[c], E::ZERO);
            c += 1;
            continue;
        }
        // x = cr Re z^n + ci Im z^n. With a conjugate partner, h z^n + conj(h z^n)
        // = 2 Re(h z^n) = 2 hr Re z^n - 2 hi Im z^n. Alone, Re(h z^n) is all the real
        // part sees, so h = cr - i ci.
        let (cr, ci) = (sol[c], sol[c + 1]);
        match partner[i] {
            Some(j) => {
                let v = Complex::new(cr * E::FRAC_1_2, -ci * E::FRAC_1_2);
                h[i] = v;
                h[j] = v.conj();
            }
            None => h[i] = Complex::new(cr, -ci),
        }
        c += 2;
    }
    h
}

/// The forward-backward averaged `order x order` covariance (lower triangle) of the
/// overlapping snapshots of `x`.
fn fb_covariance<E: FloatElement + ScalarMath>(x: &[E], order: usize) -> Vec<E> {
    let snapshots = x.len() - order + 1;
    let mut r = vec![E::ZERO; order * order];
    for s in 0..snapshots {
        let w = &x[s..s + order];
        for i in 0..order {
            for j in 0..=i {
                r[i * order + j] = w[i].mul_add(w[j], r[i * order + j]);
            }
        }
    }
    let mut fb = vec![E::ZERO; order * order];
    for i in 0..order {
        for j in 0..=i {
            let (ri, rj) = (order - 1 - j, order - 1 - i);
            let (a, b) = if ri >= rj { (ri, rj) } else { (rj, ri) };
            fb[i * order + j] = r[i * order + j] + r[a * order + b];
        }
    }
    fb
}

/// Amplitudes for `poles`, sorted by frequency.
fn finish<E: FloatElement + ScalarMath + RealValue>(x: &[E], poles: Vec<Complex<E>>) -> Vec<Exponential<E>> {
    let h = exponential_amplitudes(x, &poles);
    sorted(poles, h)
}

/// The terms sorted by frequency, then by `$|\Re z|$`.
pub(super) fn sorted<E: FloatElement + ScalarMath + RealValue>(
    poles: Vec<Complex<E>>,
    h: Vec<Complex<E>>,
) -> Vec<Exponential<E>> {
    let mut out: Vec<Exponential<E>> =
        poles.into_iter().zip(h).map(|(pole, amplitude)| Exponential { pole, amplitude }).collect();
    out.sort_by(|a, b| {
        let (fa, fb) = (a.frequency(), b.frequency());
        fa.partial_cmp(&fb).unwrap_or(core::cmp::Ordering::Equal).then(
            abs(a.pole.re).partial_cmp(&abs(b.pole.re)).unwrap_or(core::cmp::Ordering::Equal),
        )
    });
    out
}
