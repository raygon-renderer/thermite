//! Singular value decomposition of dense real and complex matrices by the one-sided
//! Jacobi method.

use alloc::vec;
use alloc::vec::Vec;

use thermite::math::ScalarMath;
use thermite::prelude::*;
use thermite_complex::{Complex, RealValue};

use super::linalg::{abs, cabs};

/// A thin singular value decomposition `$A = U \Sigma V^H$` of an `m x n` matrix, with
/// `k = min(m, n)` singular triplets.
#[derive(Debug, Clone, PartialEq)]
pub struct Svd<T, E> {
    /// Rows of `A`.
    pub m: usize,
    /// Columns of `A`.
    pub n: usize,
    /// The left singular vectors, `m x k` row-major (column `j` is `$u_j$`), with
    /// orthonormal columns, also for zero singular values.
    pub u: Vec<T>,
    /// The singular values, decreasing and nonnegative.
    pub s: Vec<E>,
    /// The right singular vectors, `n x k` row-major (column `j` is `$v_j$`), with
    /// orthonormal columns.
    pub v: Vec<T>,
}

/// The scalar a Jacobi SVD works on: a real element or a complex one.
trait Field<E>: Copy {
    fn zero() -> Self;
    fn one() -> Self;
    fn conj(self) -> Self;
    fn mul(self, b: Self) -> Self;
    fn sub(self, b: Self) -> Self;
    fn add(self, b: Self) -> Self;
    fn scale(self, e: E) -> Self;
    fn norm2(self) -> E;
    /// `self / |self|` (a unit phase), or one at zero.
    fn phase(self) -> Self;
    fn modulus(self) -> E;
}

#[thermite::no_panic_all]
impl<E: FloatElement + ScalarMath + RealValue> Field<E> for E {
    fn zero() -> Self {
        E::ZERO
    }
    fn one() -> Self {
        E::ONE
    }
    fn conj(self) -> Self {
        self
    }
    fn mul(self, b: Self) -> Self {
        self * b
    }
    fn sub(self, b: Self) -> Self {
        self - b
    }
    fn add(self, b: Self) -> Self {
        self + b
    }
    fn scale(self, e: E) -> Self {
        self * e
    }
    fn norm2(self) -> E {
        self * self
    }
    fn phase(self) -> Self {
        if self < E::ZERO { -E::ONE } else { E::ONE }
    }
    fn modulus(self) -> E {
        abs(self)
    }
}

#[thermite::no_panic_all]
impl<E: FloatElement + ScalarMath + RealValue> Field<E> for Complex<E> {
    fn zero() -> Self {
        Complex::new(E::ZERO, E::ZERO)
    }
    fn one() -> Self {
        Complex::new(E::ONE, E::ZERO)
    }
    fn conj(self) -> Self {
        Complex::conj(self)
    }
    fn mul(self, b: Self) -> Self {
        self * b
    }
    fn sub(self, b: Self) -> Self {
        self - b
    }
    fn add(self, b: Self) -> Self {
        self + b
    }
    fn scale(self, e: E) -> Self {
        self * e
    }
    fn norm2(self) -> E {
        self.re.mul_add(self.re, self.im * self.im)
    }
    fn phase(self) -> Self {
        let r = cabs(self);
        if r == E::ZERO { Self::one() } else { self * (E::ONE / r) }
    }
    fn modulus(self) -> E {
        cabs(self)
    }
}

/// The thin SVD of the real `m x n` matrix `a` (row-major).
///
/// One-sided Jacobi (M. R. Hestenes, "Inversion of matrices by biorthogonalization and
/// related results", J. SIAM 6(1), 1958): plane rotations `V` applied to the columns of
/// `A` (of `$A^T$` when `m < n`) until every pair of columns is orthogonal to working
/// precision, `$|a_p^T a_q| \le \varepsilon \lVert a_p \rVert \lVert a_q \rVert$`. Then
/// `$\sigma_j = \lVert a_j \rVert$` and `$u_j = a_j / \sigma_j$`. Besides backward
/// stability this has high relative accuracy (J. Demmel and K. Veselic, "Jacobi's method
/// is more accurate than QR", SIAM J. Matrix Anal. Appl. 13(4), 1992): for `$A = B D$`
/// with `D` diagonal (a column-graded matrix), every singular value, however small, is
/// accurate to about `$\varepsilon \kappa(B)$` relatively. Left vectors are
/// reorthogonalized against those of larger singular values. Those of zero or numerically
/// zero singular values (columns that were rounding noise) are completed to an orthonormal
/// set by Gram-Schmidt on unit vectors. Cost
/// `$O(m n^2)$` per sweep, typically 6 to 10 sweeps. Squared column norms must not
/// overflow.
///
/// # Panics
///
/// If `a.len() != m * n`.
pub fn svd<E: FloatElement + ScalarMath + RealValue>(a: &[E], m: usize, n: usize) -> Svd<E, E> {
    jacobi(a, m, n)
}

/// [`svd`] of a complex matrix, `$A = U \Sigma V^H$`. The complex rotation first turns
/// `$a_p^H a_q$` real by a phase on column `q`.
///
/// # Panics
///
/// If `a.len() != m * n`.
pub fn svd_complex<E: FloatElement + ScalarMath + RealValue>(a: &[Complex<E>], m: usize, n: usize) -> Svd<Complex<E>, E> {
    jacobi(a, m, n)
}

fn jacobi<E: FloatElement + ScalarMath + RealValue, T: Field<E>>(a: &[T], m: usize, n: usize) -> Svd<T, E> {
    assert!(a.len() == m * n, "a must be m x n");
    // Work on columns of A (m >= n) or of A^H (m < n). w is stored column-major.
    let tall = m >= n;
    let (rows, cols) = if tall { (m, n) } else { (n, m) };
    let mut w = vec![T::zero(); rows * cols];
    for i in 0..m {
        for j in 0..n {
            let x = a[i * n + j];
            if tall {
                w[j * rows + i] = x;
            } else {
                w[i * rows + j] = x.conj();
            }
        }
    }
    // V, column-major cols x cols.
    let mut v = vec![T::zero(); cols * cols];
    for j in 0..cols {
        v[j * cols + j] = T::one();
    }
    let eps = E::EPSILON;
    for _sweep in 0..60 {
        let mut rotated = false;
        for p in 0..cols {
            for q in p + 1..cols {
                let (mut alpha, mut beta, mut gamma) = (E::ZERO, E::ZERO, T::zero());
                {
                    let (cp, cq) = (&w[p * rows..(p + 1) * rows], &w[q * rows..(q + 1) * rows]);
                    for (&x, &y) in cp.iter().zip(cq) {
                        alpha = alpha + x.norm2();
                        beta = beta + y.norm2();
                        gamma = gamma.add(x.conj().mul(y));
                    }
                }
                let g = gamma.modulus();
                // Separate roots: the product of two squared norms can overflow.
                if g == E::ZERO || g <= eps * (alpha.scalar_sqrt() * beta.scalar_sqrt()) {
                    continue;
                }
                rotated = true;
                // Make a_p^H a_q real (= g) by a phase on column q, then rotate.
                let ph = gamma.phase().conj();
                let zeta = (beta - alpha) / (g + g);
                let t = {
                    let r = E::ONE / (abs(zeta) + zeta.mul_add(zeta, E::ONE).scalar_sqrt());
                    if zeta < E::ZERO { -r } else { r }
                };
                let c = E::ONE / t.mul_add(t, E::ONE).scalar_sqrt();
                let s = c * t;
                for (buf, len) in [(&mut w, rows), (&mut v, cols)] {
                    let (lo, hi) = buf.split_at_mut(q * len);
                    let cp = &mut lo[p * len..(p + 1) * len];
                    let cq = &mut hi[..len];
                    for (x, y) in cp.iter_mut().zip(cq.iter_mut()) {
                        let yq = y.mul(ph);
                        let (xp, yy) = (*x, yq);
                        *x = xp.scale(c).sub(yy.scale(s));
                        *y = xp.scale(s).add(yy.scale(c));
                    }
                }
            }
        }
        if !rotated {
            break;
        }
    }
    // Singular values and order.
    let norms: Vec<E> = (0..cols)
        .map(|j| w[j * rows..(j + 1) * rows].iter().fold(E::ZERO, |s, x| s + x.norm2()).scalar_sqrt())
        .collect();
    let mut order: Vec<usize> = (0..cols).collect();
    order.sort_by(|&i, &j| norms[j].partial_cmp(&norms[i]).unwrap_or(core::cmp::Ordering::Equal));
    let k = cols;
    // Left vectors (rows x k column-major) with completion for zero columns.
    let mut left = vec![T::zero(); rows * k];
    let mut zero_cols = Vec::new();
    for (jj, &j) in order.iter().enumerate() {
        let sj = norms[j];
        if sj == E::ZERO {
            zero_cols.push(jj);
            continue;
        }
        let inv = E::ONE / sj;
        for i in 0..rows {
            left[jj * rows + i] = w[j * rows + i].scale(inv);
        }
        // A column near the underflow range (a numerically zero singular value, e.g.
        // 1e-157) is not orthogonal to working precision: its squared entries lost their
        // digits. Reorthogonalize against the larger columns (twice, classical
        // Gram-Schmidt). A column that loses more than half its length is noise and is
        // completed like a zero one. Columns already orthogonal are unchanged to rounding.
        let (done, rest) = left.split_at_mut(jj * rows);
        let col = &mut rest[..rows];
        for _ in 0..2 {
            for c in (0..jj).filter(|c| !zero_cols.contains(c)) {
                let q = &done[c * rows..(c + 1) * rows];
                let mut d = T::zero();
                for (&qi, &x) in q.iter().zip(col.iter()) {
                    d = d.add(qi.conj().mul(x));
                }
                for (x, &qi) in col.iter_mut().zip(q) {
                    *x = x.sub(qi.mul(d));
                }
            }
        }
        let r = col.iter().fold(E::ZERO, |s, x| s + x.norm2()).scalar_sqrt();
        if r < E::FRAC_1_2 {
            zero_cols.push(jj);
        } else {
            let inv = E::ONE / r;
            for x in col.iter_mut() {
                *x = x.scale(inv);
            }
        }
    }
    let mut e = 0;
    for &jj in &zero_cols {
        // Next unit vector with a usable residual against the columns so far.
        loop {
            let mut cand = vec![T::zero(); rows];
            cand[e % rows] = T::one();
            e += 1;
            for _ in 0..2 {
                for c in 0..k {
                    if c == jj || (zero_cols.contains(&c) && c > jj) {
                        continue;
                    }
                    let col = &left[c * rows..(c + 1) * rows];
                    let mut d = T::zero();
                    for (&q, &x) in col.iter().zip(&cand) {
                        d = d.add(q.conj().mul(x));
                    }
                    for (x, &q) in cand.iter_mut().zip(col) {
                        *x = x.sub(q.mul(d));
                    }
                }
            }
            let r = cand.iter().fold(E::ZERO, |s, x| s + x.norm2()).scalar_sqrt();
            if r > E::FRAC_1_2 || e > 2 * rows {
                let inv = E::ONE / r;
                for i in 0..rows {
                    left[jj * rows + i] = cand[i].scale(inv);
                }
                break;
            }
        }
    }
    let s: Vec<E> = order.iter().map(|&j| norms[j]).collect();
    // Right vectors (cols x k column-major), permuted.
    let mut right = vec![T::zero(); cols * k];
    for (jj, &j) in order.iter().enumerate() {
        right[jj * cols..(jj + 1) * cols].copy_from_slice(&v[j * cols..(j + 1) * cols]);
    }
    // A = W V^H with W = U S: for m >= n, U = left (m x k), V = right (n x k). For m < n
    // we decomposed A^H = U' S V'^H, so A = V' S U'^H: U = right (m x k), V = left (n x k).
    let (uc, vc, um, vm) = if tall { (left, right, m, n) } else { (right, left, m, n) };
    let to_rows = |c: &[T], r: usize| {
        let mut out = vec![T::zero(); r * k];
        for j in 0..k {
            for i in 0..r {
                out[i * k + j] = c[j * r + i];
            }
        }
        out
    };
    Svd { m, n, u: to_rows(&uc, um), s, v: to_rows(&vc, vm) }
}
