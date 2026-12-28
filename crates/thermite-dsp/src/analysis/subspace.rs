//! Subspace frequency estimation: the dense symmetric eigenproblem (largest pairs) and the
//! MUSIC pseudospectrum.

use alloc::vec;
use alloc::vec::Vec;

use thermite::math::ScalarMath;
use thermite::prelude::*;

use super::dpss::eigh_tridiagonal_top;
use super::linalg::pow2_normalize;

/// The `count` largest eigenvalues (decreasing) and their unit eigenvectors (rows of `n`)
/// of the symmetric `n x n` matrix `a` (row-major, only the lower triangle is read):
/// Householder reduction to tridiagonal form, [`eigh_tridiagonal_top`], and the
/// reflections applied back to the vectors.
///
/// # Panics
///
/// If `a` is not `n x n` or `count > n`.
pub fn eigh_top<E: FloatElement + ScalarMath>(a: &[E], n: usize, count: usize) -> (Vec<E>, Vec<E>) {
    assert!(a.len() == n * n && count <= n && n > 0, "a must be n x n and count <= n");
    // Symmetrize from the lower triangle into a working copy.
    let mut m = vec![E::ZERO; n * n];
    for i in 0..n {
        for j in 0..=i {
            m[i * n + j] = a[i * n + j];
            m[j * n + i] = a[i * n + j];
        }
    }
    // Squared entries leave the range long before the entries do.
    let (undo, scalings) = pow2_normalize(&mut m);
    let mut off = vec![E::ZERO; n.saturating_sub(1)];
    // Householder vectors, one per step k (acting on entries k + 1..n).
    let mut reflectors: Vec<Vec<E>> = Vec::new();
    for k in 0..n.saturating_sub(2) {
        let len = n - k - 1;
        let mut v: Vec<E> = (0..len).map(|i| m[(k + 1 + i) * n + k]).collect();
        let norm = v.iter().fold(E::ZERO, |s, &x| x.mul_add(x, s)).scalar_sqrt();
        if norm == E::ZERO {
            off[k] = E::ZERO;
            reflectors.push(Vec::new());
            continue;
        }
        let alpha = if v[0] > E::ZERO { -norm } else { norm };
        v[0] = v[0] - alpha;
        let vn = v.iter().fold(E::ZERO, |s, &x| x.mul_add(x, s)).scalar_sqrt();
        if vn == E::ZERO {
            off[k] = alpha;
            reflectors.push(Vec::new());
            continue;
        }
        for x in &mut v {
            *x = *x / vn;
        }
        // p = A_sub v, K = v^T p, q = p - K v, A_sub -= 2 (v q^T + q v^T).
        let mut p = vec![E::ZERO; len];
        for i in 0..len {
            let mut s = E::ZERO;
            for j in 0..len {
                s = m[(k + 1 + i) * n + k + 1 + j].mul_add(v[j], s);
            }
            p[i] = s;
        }
        let kk = v.iter().zip(&p).fold(E::ZERO, |s, (&x, &y)| x.mul_add(y, s));
        let q: Vec<E> = p.iter().zip(&v).map(|(&pi, &vi)| pi - kk * vi).collect();
        let two = E::ONE + E::ONE;
        for i in 0..len {
            for j in 0..len {
                let idx = (k + 1 + i) * n + k + 1 + j;
                m[idx] = m[idx] - two * (v[i] * q[j] + q[i] * v[j]);
            }
        }
        off[k] = alpha;
        reflectors.push(v);
    }
    if n >= 2 {
        off[n - 2] = m[(n - 1) * n + n - 2];
    }
    let diag: Vec<E> = (0..n).map(|i| m[i * n + i]).collect();
    let mut eig = eigh_tridiagonal_top(&diag, &off, count);
    for v in &mut eig.values {
        for _ in 0..scalings {
            *v = *v * undo;
        }
    }
    let mut vectors = eig.vectors;
    // Back-transform: Q w with Q = H_0 H_1 ..., so the last reflection applies first.
    for c in 0..count {
        let w = &mut vectors[c * n..(c + 1) * n];
        for (k, v) in reflectors.iter().enumerate().rev() {
            if v.is_empty() {
                continue;
            }
            let dot = v.iter().zip(&w[k + 1..]).fold(E::ZERO, |s, (&a, &b)| a.mul_add(b, s));
            let d2 = dot + dot;
            for (wi, &vi) in w[k + 1..].iter_mut().zip(v) {
                *wi = *wi - d2 * vi;
            }
        }
    }
    (eig.values, vectors)
}

/// The MUSIC pseudospectrum (R. O. Schmidt, "Multiple emitter location and signal
/// parameter estimation", IEEE Trans. Antennas Propag. 34(3), 1986) of the real signal `x`
/// at frequencies `freqs` (cycles per sample): from the `order x order` covariance of
/// overlapping snapshots, forward-backward averaged, the `dims`-dimensional signal subspace
/// `S` (the largest eigenvectors, two per real sinusoid), and `$P(f) = 1 / (\lVert a
/// \rVert^2 - \lVert S^T a \rVert^2)$` for the steering vector `$a_m = e^{2\pi i f m}$`:
/// the reciprocal squared distance of `a` from the signal subspace, which peaks sharply
/// at the sinusoids' frequencies. Super-resolution needs `dims` right and noise roughly
/// white.
///
/// # Panics
///
/// If `x` is shorter than `order`, or `dims >= order`.
pub fn music<E: FloatElement + ScalarMath>(x: &[E], order: usize, dims: usize, freqs: &[E]) -> Vec<E> {
    let n = x.len();
    assert!(n >= order && dims < order && order > 0, "need order <= len and dims < order");
    let snapshots = n - order + 1;
    let mut r = vec![E::ZERO; order * order];
    for s in 0..snapshots {
        let w = &x[s..s + order];
        for i in 0..order {
            for j in 0..=i {
                r[i * order + j] = w[i].mul_add(w[j], r[i * order + j]);
            }
        }
    }
    // Forward-backward: R + J R J (J the exchange matrix), lower triangle.
    let mut fb = vec![E::ZERO; order * order];
    for i in 0..order {
        for j in 0..=i {
            let (ri, rj) = (order - 1 - j, order - 1 - i);
            // (J R J)_{ij} = R_{n-1-i, n-1-j}, read from the lower triangle.
            let (a, b) = if ri >= rj { (ri, rj) } else { (rj, ri) };
            fb[i * order + j] = r[i * order + j] + r[a * order + b];
        }
    }
    let (_, vecs) = eigh_top(&fb, order, dims);
    let len = E::from_int(order as thermite::LargeInt);
    freqs
        .iter()
        .map(|&f| {
            let mut proj = E::ZERO;
            for d in 0..dims {
                let v = &vecs[d * order..(d + 1) * order];
                let (mut re, mut im) = (E::ZERO, E::ZERO);
                for (m, &vm) in v.iter().enumerate() {
                    let t = (f + f) * E::from_int(m as thermite::LargeInt);
                    // Reduce t (turns times 2) by its integer part for the trig argument.
                    let t = t - E::floor(t / (E::ONE + E::ONE)) * (E::ONE + E::ONE);
                    re = vm.mul_add(t.scalar_cos_pi(), re);
                    im = vm.mul_add(t.scalar_sin_pi(), im);
                }
                proj = re.mul_add(re, im.mul_add(im, proj));
            }
            E::ONE / (len - proj)
        })
        .collect()
}
