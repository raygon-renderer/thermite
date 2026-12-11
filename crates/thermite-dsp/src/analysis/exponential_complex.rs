//! The exponential estimators for complex signals (analytic signals, baseband I/Q):
//! the model `$x_n = \sum_k h_k z_k^n$` with no conjugate symmetry, so one exponential
//! per complex tone.

use alloc::vec;
use alloc::vec::Vec;

use thermite::math::ScalarMath;
use thermite::prelude::*;
use thermite_complex::{Complex, RealValue};

use super::exponential::{Esprit, Exponential, Prony, music_poles, sorted};
use super::linalg::{NoConvergence, eigh_top_complex, eigvals_complex, lstsq_complex};
use super::roots::poly_roots_complex;
use super::svd::svd_complex;

/// [`prony`](super::prony) for a complex signal. [`Prony::ModifiedCovariance`] adds the
/// backward equations `$\bar x_n + \sum_k a_k \bar x_{n+k} = 0$`, exact for undamped
/// exponentials (whose backward prediction polynomial has the roots `$1/z_k = \bar
/// z_k$`).
///
/// # Panics
///
/// If `count == 0` or `x.len() < 2 count`.
pub fn prony_complex<E: FloatElement + ScalarMath + RealValue>(
    x: &[Complex<E>],
    count: usize,
    method: Prony,
) -> Vec<Exponential<E>> {
    let n = x.len();
    let p = count;
    assert!(p > 0 && n >= 2 * p, "need count > 0 and at least 2 count samples");
    let rows = n - p;
    let total = match method {
        Prony::LeastSquares => rows,
        Prony::ModifiedCovariance => 2 * rows,
    };
    let zero = Complex::new(E::ZERO, E::ZERO);
    let mut a = vec![zero; total * p];
    let mut b = vec![zero; total];
    for r in 0..rows {
        for k in 0..p {
            a[r * p + k] = x[p + r - 1 - k];
        }
        b[r] = -x[p + r];
    }
    if method == Prony::ModifiedCovariance {
        for r in 0..rows {
            for k in 0..p {
                a[(rows + r) * p + k] = x[r + 1 + k].conj();
            }
            b[rows + r] = -x[r].conj();
        }
    }
    let coef = lstsq_complex(&a, total, p, &b, 1);
    let mut poly = Vec::with_capacity(p + 1);
    poly.push(Complex::new(E::ONE, E::ZERO));
    poly.extend_from_slice(&coef);
    finish(x, poly_roots_complex(&poly))
}

/// [`matrix_pencil`](super::matrix_pencil) for a complex signal: the principal
/// right singular vectors of `$\bar Y$` by [`svd_complex`](super::svd_complex) (which
/// span the vectors `$(1, z, \dots, z^L)$`), the poles as the eigenvalues of
/// `$V_1^{+} V_2$` by [`eigvals_complex`].
///
/// # Errors
///
/// [`NoConvergence`] from [`eigvals_complex`].
///
/// # Panics
///
/// If `count == 0`, `pencil < count` or `x.len() < pencil + count`.
pub fn matrix_pencil_complex<E: FloatElement + ScalarMath + RealValue>(
    x: &[Complex<E>],
    count: usize,
    pencil: usize,
) -> Result<Vec<Exponential<E>>, NoConvergence> {
    let n = x.len();
    let (l, m) = (pencil, count);
    assert!(m > 0 && l >= m && n >= l + m, "need 0 < count <= pencil and len >= pencil + count");
    // The right singular vectors of conj(Y), Y_ij = x[i + j], span the vectors
    // (1, z, ..., z^L) (those of Y span their conjugates).
    let (rows, cols) = (n - l, l + 1);
    let mut y = Vec::with_capacity(rows * cols);
    for i in 0..rows {
        y.extend(x[i..i + cols].iter().map(|z| z.conj()));
    }
    let dec = svd_complex(&y, rows, cols);
    let k = dec.s.len();
    // Subspace vectors as rows of `cols`.
    let mut vecs = Vec::with_capacity(m * cols);
    for c in 0..m {
        vecs.extend((0..cols).map(|i| dec.v[i * k + c]));
    }
    Ok(finish(x, invariance(&vecs, cols, m, Esprit::LeastSquares)?))
}

/// [`esprit`](super::esprit) for a complex signal, from the forward-backward covariance
/// `$R + J \bar R J$`.
///
/// # Errors
///
/// [`NoConvergence`] from [`eigvals_complex`].
///
/// # Panics
///
/// If `count == 0`, `order <= count` or `x.len() < order`.
pub fn esprit_complex<E: FloatElement + ScalarMath + RealValue>(
    x: &[Complex<E>],
    order: usize,
    count: usize,
    method: Esprit,
) -> Result<Vec<Exponential<E>>, NoConvergence> {
    let (m, d) = (order, count);
    assert!(d > 0 && m > d && x.len() >= m, "need 0 < count < order <= len");
    let r = covariance(x, m, true);
    let (_, vecs) = eigh_top_complex(&r, m, d);
    Ok(finish(x, invariance(&vecs, m, d, method)?))
}

/// [`root_music`](super::root_music) for a complex signal: `$D(z) = z^{m-1} \sum_{i,j}
/// (I - S S^H)_{ji} z^{j-i}$` from the forward-backward covariance, the `count` pair
/// representatives nearest the unit circle, projected onto it.
///
/// # Panics
///
/// If `count == 0`, `order <= count` or `x.len() < order`.
pub fn root_music_complex<E: FloatElement + ScalarMath + RealValue>(
    x: &[Complex<E>],
    order: usize,
    count: usize,
) -> Vec<Exponential<E>> {
    let (m, d) = (order, count);
    assert!(d > 0 && m > d && x.len() >= m, "need 0 < count < order <= len");
    let r = covariance(x, m, true);
    let (_, vecs) = eigh_top_complex(&r, m, d);
    let zero = Complex::new(E::ZERO, E::ZERO);
    let deg = 2 * m - 2;
    let mut poly = vec![zero; deg + 1];
    // On |z| = 1, a^H C a = sum_{i,j} conj(z)^i C_ij z^j = sum_{i,j} C_ij z^{j-i} with
    // a_i = z^i and C = I - S S^H (the subspace vectors are the rows of `vecs`).
    for i in 0..m {
        for j in 0..m {
            let mut pij = zero;
            for q in 0..d {
                pij += vecs[q * m + i] * vecs[q * m + j].conj();
            }
            let cij = if i == j { Complex::new(E::ONE, E::ZERO) - pij } else { -pij };
            let k = j + m - 1 - i;
            poly[deg - k] += cij;
        }
    }
    finish(x, music_poles(&poly_roots_complex(&poly), d, false))
}

/// The least-squares amplitudes of `$x_n = \sum_k h_k z_k^n$` for a complex signal and
/// the given poles, in the same order, by [`lstsq_complex`] on the Vandermonde matrix.
///
/// # Panics
///
/// If `x.len() < poles.len()`.
pub fn exponential_amplitudes_complex<E: FloatElement + ScalarMath + RealValue>(
    x: &[Complex<E>],
    poles: &[Complex<E>],
) -> Vec<Complex<E>> {
    let (n, k) = (x.len(), poles.len());
    assert!(n >= k, "need at least as many samples as poles");
    let mut a = vec![Complex::new(E::ZERO, E::ZERO); n * k];
    for (c, &z) in poles.iter().enumerate() {
        let mut w = Complex::new(E::ONE, E::ZERO);
        for r in 0..n {
            a[r * k + c] = w;
            w *= z;
        }
    }
    lstsq_complex(&a, n, k, x, 1)
}

/// `$\sum_s w_s w_s^H$` over the snapshots `$w_s = x_{s..s+m}$` (full matrix), plus
/// `$J \bar R J$` when `fb`.
fn covariance<E: FloatElement + ScalarMath + RealValue>(x: &[Complex<E>], m: usize, fb: bool) -> Vec<Complex<E>> {
    let zero = Complex::new(E::ZERO, E::ZERO);
    let mut r = vec![zero; m * m];
    for s in 0..=x.len() - m {
        let w = &x[s..s + m];
        for i in 0..m {
            for j in 0..=i {
                r[i * m + j] += w[i] * w[j].conj();
            }
        }
    }
    for i in 0..m {
        for j in i + 1..m {
            r[i * m + j] = r[j * m + i].conj();
        }
    }
    if !fb {
        return r;
    }
    let mut out = vec![zero; m * m];
    for i in 0..m {
        for j in 0..m {
            out[i * m + j] = r[i * m + j] + r[(m - 1 - i) * m + (m - 1 - j)].conj();
        }
    }
    out
}

/// The poles from a signal subspace (`d` rows of `m`): `$\Psi$` solving `$S_1 \Psi
/// \approx S_2$` by `method`, then its eigenvalues.
fn invariance<E: FloatElement + ScalarMath + RealValue>(
    vecs: &[Complex<E>],
    m: usize,
    d: usize,
    method: Esprit,
) -> Result<Vec<Complex<E>>, NoConvergence> {
    let zero = Complex::new(E::ZERO, E::ZERO);
    let rows = m - 1;
    let mut s1 = vec![zero; rows * d];
    let mut s2 = vec![zero; rows * d];
    for k in 0..d {
        let v = &vecs[k * m..(k + 1) * m];
        for i in 0..rows {
            s1[i * d + k] = v[i];
            s2[i * d + k] = v[i + 1];
        }
    }
    let psi = match method {
        Esprit::LeastSquares => lstsq_complex(&s1, rows, d, &s2, d),
        Esprit::TotalLeastSquares => {
            let w = 2 * d;
            let col = |c: usize, i: usize| if c < d { s1[i * d + c] } else { s2[i * d + c - d] };
            // E: the right singular vectors of [S1 S2]; ev[c * w + r] = E[r][c].
            let ev: Vec<Complex<E>> = if rows >= w {
                let mut st = vec![zero; rows * w];
                for i in 0..rows {
                    for c in 0..w {
                        st[i * w + c] = col(c, i);
                    }
                }
                let dec = svd_complex(&st, rows, w);
                (0..w * w).map(|t| dec.v[(t % w) * w + t / w]).collect()
            } else {
                // Thin SVD lacks the null-space vectors: eigenvectors of [S1 S2]^H [S1 S2].
                let mut c = vec![zero; w * w];
                for a in 0..w {
                    for b in 0..=a {
                        let mut s = zero;
                        for i in 0..rows {
                            s += col(a, i) * col(b, i).conj();
                        }
                        // Entry (a, b) is sum_i conj(col a) col b, the conjugate of s.
                        c[a * w + b] = s.conj();
                    }
                }
                eigh_top_complex(&c, w, w).1
            };
            // E[r][c] = ev[c * w + r]. Psi = -E12 E22^{-1}: solve E22^T Psi^T = -E12^T.
            let mut e22t = vec![zero; d * d];
            let mut e12t = vec![zero; d * d];
            for i in 0..d {
                for j in 0..d {
                    e22t[i * d + j] = ev[(d + i) * w + d + j];
                    e12t[i * d + j] = -ev[(d + i) * w + j];
                }
            }
            let psit = lstsq_complex(&e22t, d, d, &e12t, d);
            let mut psi = vec![zero; d * d];
            for i in 0..d {
                for j in 0..d {
                    psi[i * d + j] = psit[j * d + i];
                }
            }
            psi
        }
    };
    eigvals_complex(&psi, d)
}

fn finish<E: FloatElement + ScalarMath + RealValue>(x: &[Complex<E>], poles: Vec<Complex<E>>) -> Vec<Exponential<E>> {
    let h = exponential_amplitudes_complex(x, &poles);
    sorted(poles, h)
}
