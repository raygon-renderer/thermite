//! Dense linear algebra for the parametric estimators: eigenvalues of a general real
//! matrix (balancing, Hessenberg reduction, Francis double-shift QR) and least squares by
//! Householder QR. Matrices are row-major slices.

use alloc::vec;
use alloc::vec::Vec;

use thermite::math::ScalarMath;
use thermite::prelude::*;
use thermite_complex::{Complex, RealValue};

#[inline(always)]
#[thermite::no_panic]
pub(crate) fn abs<E: FloatElement>(x: E) -> E {
    if x < E::ZERO { -x } else { x }
}

#[inline(always)]
#[thermite::no_panic]
pub(crate) fn max<E: FloatElement>(a: E, b: E) -> E {
    if b > a { b } else { a }
}

#[inline(always)]
#[thermite::no_panic]
pub(crate) fn min<E: FloatElement>(a: E, b: E) -> E {
    if b < a { b } else { a }
}

/// `|a|` with the sign of `b`.
#[inline(always)]
#[thermite::no_panic]
fn sign<E: FloatElement>(a: E, b: E) -> E {
    if b < E::ZERO { -abs(a) } else { abs(a) }
}

/// `|z|` without overflow or underflow in the squares.
#[inline(always)]
#[thermite::no_panic]
pub(crate) fn cabs<E: FloatElement + ScalarMath + RealValue>(z: Complex<E>) -> E {
    let (a, b) = (abs(z.re), abs(z.im));
    let (hi, lo) = (max(a, b), min(a, b));
    if hi == E::ZERO {
        return E::ZERO;
    }
    let r = lo / hi;
    hi * r.mul_add(r, E::ONE).scalar_sqrt()
}

/// `a / b` by Smith's scaling (R. L. Smith, "Algorithm 116: Complex division", Commun.
/// ACM 5(8), 1962), which does not overflow or underflow in `$|b|^2$`.
#[inline(always)]
#[thermite::no_panic]
pub(crate) fn cdiv<E: FloatElement + ScalarMath + RealValue>(a: Complex<E>, b: Complex<E>) -> Complex<E> {
    if abs(b.re) >= abs(b.im) {
        let r = b.im / b.re;
        let d = b.im.mul_add(r, b.re);
        Complex::new(a.im.mul_add(r, a.re) / d, (a.im - a.re * r) / d)
    } else {
        let r = b.re / b.im;
        let d = b.re.mul_add(r, b.im);
        Complex::new(a.re.mul_add(r, a.im) / d, (a.im * r - a.re) / d)
    }
}

/// The shifted QR iteration did not converge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NoConvergence;

impl core::fmt::Display for NoConvergence {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("the shifted QR iteration did not converge")
    }
}

/// The eigenvalues of the general real `n x n` matrix `a` (row-major), each listed as
/// often as its algebraic multiplicity: real ones with a zero imaginary part, complex
/// ones in exact conjugate pairs (positive imaginary part first), in no particular order.
///
/// The matrix is balanced by powers of two (B. N. Parlett and C. Reinsch, "Balancing a
/// matrix for calculation of eigenvalues and eigenvectors", Numer. Math. 13, 1969),
/// reduced to upper Hessenberg form by Householder reflections, and the Hessenberg matrix
/// is deflated by the Francis implicit double-shift QR iteration (J. G. F. Francis, "The
/// QR transformation, part 2", Comput. J. 4(4), 1962, in the form of
/// R. S. Martin, G. Peters and J. H. Wilkinson, "The QR algorithm for real Hessenberg
/// matrices", Numer. Math. 14, 1970), with exceptional shifts after 10 and 20 stalled
/// iterations. Backward stable: the eigenvalues are exact for a matrix within a small
/// multiple of `$\varepsilon \lVert A \rVert$` of the balanced `a`. A simple eigenvalue's
/// error is that times its condition number.
///
/// # Errors
///
/// [`NoConvergence`] if an eigenvalue has not deflated after 30 iterations, or if an entry is
/// not finite.
///
/// # Panics
///
/// If `a.len() != n * n`.
pub fn eigvals<E: FloatElement + ScalarMath + RealValue>(a: &[E], n: usize) -> Result<Vec<Complex<E>>, NoConvergence> {
    assert!(a.len() == n * n, "a must be n x n");
    // Balancing divides an infinite column sum forever.
    if a.iter().any(|&x| x - x != E::ZERO) {
        return Err(NoConvergence);
    }
    let mut h = a.to_vec();
    // Products of entries (the 2 x 2 deflation, the shifts) overflow above about the
    // square root of the largest float and lose everything near the subnormals: scale by
    // a power of two (exact) into a safe range first and back at the end.
    let (undo, count) = pow2_normalize(&mut h);
    balance(&mut h, n);
    hessenberg(&mut h, n);
    let mut out = hqr(&mut h, n)?;
    for z in &mut out {
        for _ in 0..count {
            *z = Complex::new(z.re * undo, z.im * undo);
        }
    }
    Ok(out)
}

/// Scales `h` by a power of two (in steps of `$2^{16}$`, exact) so its largest magnitude
/// lies in `$[2^{-16}, 2^{16})$`, and returns the step and count that undo it. A zero or
/// non-finite matrix is left alone.
#[thermite::no_panic]
pub(super) fn pow2_normalize<E: FloatElement>(h: &mut [E]) -> (E, usize) {
    let mut m = h.iter().fold(E::ZERO, |m, &x| max(m, abs(x)));
    let big = E::from_int(1 << 16);
    let small = E::ONE / big;
    if m == E::ZERO || m - m != E::ZERO {
        return (E::ONE, 0);
    }
    let (by, undo) = if m >= big { (small, big) } else { (big, small) };
    let mut count = 0;
    while m >= big || m < small {
        m = m * by;
        count += 1;
    }
    for _ in 0..count {
        for x in h.iter_mut() {
            *x = *x * by;
        }
    }
    (undo, count)
}

/// Parlett-Reinsch balancing by powers of two (no permutations), in place.
fn balance<E: FloatElement>(a: &mut [E], n: usize) {
    let radix = E::ONE + E::ONE;
    let sqrdx = radix * radix;
    let thresh = E::from_ratio(95, 100);
    loop {
        let mut done = true;
        for i in 0..n {
            let (mut c, mut r) = (E::ZERO, E::ZERO);
            for j in 0..n {
                if j != i {
                    c = c + abs(a[j * n + i]);
                    r = r + abs(a[i * n + j]);
                }
            }
            if c == E::ZERO || r == E::ZERO {
                continue;
            }
            let s = c + r;
            let mut f = E::ONE;
            let mut g = r / radix;
            while c < g {
                f = f * radix;
                c = c * sqrdx;
            }
            g = r * radix;
            while c > g {
                f = f / radix;
                c = c / sqrdx;
            }
            if (c + r) / f < thresh * s {
                done = false;
                let g = E::ONE / f;
                for j in 0..n {
                    a[i * n + j] = a[i * n + j] * g;
                }
                for j in 0..n {
                    a[j * n + i] = a[j * n + i] * f;
                }
            }
        }
        if done {
            break;
        }
    }
}

/// Householder reduction to upper Hessenberg form (similarity), in place. The entries
/// below the subdiagonal are set to zero.
fn hessenberg<E: FloatElement + ScalarMath>(a: &mut [E], n: usize) {
    let mut v = vec![E::ZERO; n];
    for k in 0..n.saturating_sub(2) {
        let len = n - k - 1;
        let mut scale = E::ZERO;
        for i in 0..len {
            scale = max(scale, abs(a[(k + 1 + i) * n + k]));
        }
        if scale == E::ZERO {
            continue;
        }
        let mut norm2 = E::ZERO;
        for i in 0..len {
            v[i] = a[(k + 1 + i) * n + k] / scale;
            norm2 = v[i].mul_add(v[i], norm2);
        }
        let alpha = -sign(norm2.scalar_sqrt(), v[0]);
        // H = I - beta v v^T, beta = 2 / v^T v, v^T v = 2 (|x|^2 - alpha x_0) without
        // cancellation since alpha and x_0 have opposite signs.
        let vtv = (norm2 - alpha * v[0]) * (E::ONE + E::ONE);
        v[0] = v[0] - alpha;
        if vtv == E::ZERO {
            continue;
        }
        let beta = (E::ONE + E::ONE) / vtv;
        // Left: rows k + 1.., columns k...
        for j in k..n {
            let mut d = E::ZERO;
            for i in 0..len {
                d = v[i].mul_add(a[(k + 1 + i) * n + j], d);
            }
            let d = d * beta;
            for i in 0..len {
                let idx = (k + 1 + i) * n + j;
                a[idx] = (-d).mul_add(v[i], a[idx]);
            }
        }
        // Right: all rows, columns k + 1...
        for i in 0..n {
            let row = &mut a[i * n + k + 1..i * n + n];
            let mut d = E::ZERO;
            for (x, &vi) in row.iter().zip(&v[..len]) {
                d = vi.mul_add(*x, d);
            }
            let d = d * beta;
            for (x, &vi) in row.iter_mut().zip(&v[..len]) {
                *x = (-d).mul_add(vi, *x);
            }
        }
        for i in 1..len {
            a[(k + 1 + i) * n + k] = E::ZERO;
        }
    }
}

/// Francis double-shift QR on an upper Hessenberg matrix (Martin, Peters and Wilkinson 1970).
#[allow(clippy::many_single_char_names, unused_assignments)]
fn hqr<E: FloatElement + ScalarMath + RealValue>(a: &mut [E], n: usize) -> Result<Vec<Complex<E>>, NoConvergence> {
    let mut out = vec![Complex::new(E::ZERO, E::ZERO); n];
    let at = |i: usize, j: usize| i * n + j;
    let mut anorm = E::ZERO;
    for i in 0..n {
        for j in i.saturating_sub(1)..n {
            anorm = anorm + abs(a[at(i, j)]);
        }
    }
    let eps = E::EPSILON;
    let (mut p, mut q, mut r) = (E::ZERO, E::ZERO, E::ZERO);
    let mut t = E::ZERO;
    let mut nn = n as isize - 1;
    let mut its = 0usize;
    while nn >= 0 {
        let nu = nn as usize;
        // Look for a single small subdiagonal element.
        let mut l = nu;
        while l > 0 {
            let mut s = abs(a[at(l - 1, l - 1)]) + abs(a[at(l, l)]);
            if s == E::ZERO {
                s = anorm;
            }
            if abs(a[at(l, l - 1)]) <= eps * s {
                a[at(l, l - 1)] = E::ZERO;
                break;
            }
            l -= 1;
        }
        let mut x = a[at(nu, nu)];
        if l == nu {
            out[nu] = Complex::new(x + t, E::ZERO);
            nn -= 1;
            its = 0;
            continue;
        }
        let mut y = a[at(nu - 1, nu - 1)];
        let mut w = a[at(nu, nu - 1)] * a[at(nu - 1, nu)];
        if l == nu - 1 {
            // A 2 x 2 block deflates.
            p = (y - x) * E::FRAC_1_2;
            q = p.mul_add(p, w);
            let z = abs(q).scalar_sqrt();
            x = x + t;
            if q >= E::ZERO {
                let z = p + sign(z, p);
                out[nu - 1] = Complex::new(x + z, E::ZERO);
                out[nu] = Complex::new(if z != E::ZERO { x - w / z } else { x + z }, E::ZERO);
            } else {
                out[nu - 1] = Complex::new(x + p, z);
                out[nu] = Complex::new(x + p, -z);
            }
            nn -= 2;
            its = 0;
            continue;
        }
        if its == 30 {
            return Err(NoConvergence);
        }
        if its == 10 || its == 20 {
            // Exceptional shift.
            t = t + x;
            for i in 0..=nu {
                a[at(i, i)] = a[at(i, i)] - x;
            }
            let s = abs(a[at(nu, nu - 1)]) + abs(a[at(nu - 1, nu - 2)]);
            x = E::from_ratio(3, 4) * s;
            y = x;
            w = E::from_ratio(-7, 16) * s * s;
        }
        its += 1;
        // Look for two consecutive small subdiagonal elements.
        let mut m = nu - 2;
        loop {
            let z = a[at(m, m)];
            let rr = x - z;
            let s = y - z;
            p = (rr * s - w) / a[at(m + 1, m)] + a[at(m, m + 1)];
            q = a[at(m + 1, m + 1)] - z - rr - s;
            r = a[at(m + 2, m + 1)];
            let s = abs(p) + abs(q) + abs(r);
            p = p / s;
            q = q / s;
            r = r / s;
            if m == l {
                break;
            }
            let u = abs(a[at(m, m - 1)]) * (abs(q) + abs(r));
            let v = abs(p) * (abs(a[at(m - 1, m - 1)]) + abs(z) + abs(a[at(m + 1, m + 1)]));
            if u <= eps * v {
                break;
            }
            m -= 1;
        }
        for i in m..nu - 1 {
            a[at(i + 2, i)] = E::ZERO;
            if i != m {
                a[at(i + 2, i - 1)] = E::ZERO;
            }
        }
        // Double QR step on rows l..=nn and columns m..=nn.
        let mut k = m;
        while k < nu {
            if k != m {
                p = a[at(k, k - 1)];
                q = a[at(k + 1, k - 1)];
                r = if k + 1 != nu { a[at(k + 2, k - 1)] } else { E::ZERO };
                x = abs(p) + abs(q) + abs(r);
                if x != E::ZERO {
                    p = p / x;
                    q = q / x;
                    r = r / x;
                }
            }
            let s = sign(p.mul_add(p, q.mul_add(q, r * r)).scalar_sqrt(), p);
            if s != E::ZERO {
                if k == m {
                    if l != m {
                        a[at(k, k - 1)] = -a[at(k, k - 1)];
                    }
                } else {
                    a[at(k, k - 1)] = -s * x;
                }
                p = p + s;
                x = p / s;
                y = q / s;
                let z = r / s;
                q = q / p;
                r = r / p;
                for j in k..=nu {
                    let mut pp = q.mul_add(a[at(k + 1, j)], a[at(k, j)]);
                    if k + 1 != nu {
                        pp = r.mul_add(a[at(k + 2, j)], pp);
                        a[at(k + 2, j)] = (-pp).mul_add(z, a[at(k + 2, j)]);
                    }
                    a[at(k + 1, j)] = (-pp).mul_add(y, a[at(k + 1, j)]);
                    a[at(k, j)] = (-pp).mul_add(x, a[at(k, j)]);
                }
                let mmin = if nu < k + 3 { nu } else { k + 3 };
                for i in l..=mmin {
                    let mut pp = x.mul_add(a[at(i, k)], y * a[at(i, k + 1)]);
                    if k + 1 != nu {
                        pp = z.mul_add(a[at(i, k + 2)], pp);
                        a[at(i, k + 2)] = (-pp).mul_add(r, a[at(i, k + 2)]);
                    }
                    a[at(i, k + 1)] = (-pp).mul_add(q, a[at(i, k + 1)]);
                    a[at(i, k)] = a[at(i, k)] - pp;
                }
            }
            k += 1;
        }
    }
    Ok(out)
}

/// `$\sqrt{z}$`, principal branch.
#[inline(always)]
#[thermite::no_panic]
fn csqrt<E: FloatElement + ScalarMath + RealValue>(z: Complex<E>) -> Complex<E> {
    let r = cabs(z);
    if r == E::ZERO {
        return z;
    }
    let t = ((r + abs(z.re)) * E::FRAC_1_2).scalar_sqrt();
    let h = z.im / (t + t);
    if z.re >= E::ZERO { Complex::new(t, h) } else { Complex::new(abs(h), sign(t, z.im)) }
}

/// `|re| + |im|`, the cheap modulus for deflation tests.
#[inline(always)]
#[thermite::no_panic]
fn cabs1<E: FloatElement + RealValue>(z: Complex<E>) -> E {
    abs(z.re) + abs(z.im)
}

/// The eigenvalues of the general complex `n x n` matrix `a` (row-major), each listed
/// as often as its algebraic multiplicity, in no particular order.
///
/// Householder reduction to upper Hessenberg form, then the implicit single-shift QR
/// iteration with Wilkinson shifts (the eigenvalue of the trailing `2 x 2` block nearer
/// its last diagonal entry), chased with complex Givens rotations, and exceptional shifts
/// after 10 and 20 stalled iterations (J. G. F. Francis, "The QR transformation, part 2",
/// Comput. J. 4(4), 1962; J. H. Wilkinson, "The Algebraic Eigenvalue Problem", Oxford,
/// 1965, ch. 8). Backward stable like
/// [`eigvals`], with no balancing is done.
///
/// # Errors
///
/// [`NoConvergence`] if an eigenvalue has not deflated after 30 iterations.
///
/// # Panics
///
/// If `a.len() != n * n`.
pub fn eigvals_complex<E: FloatElement + ScalarMath + RealValue>(
    a: &[Complex<E>],
    n: usize,
) -> Result<Vec<Complex<E>>, NoConvergence> {
    assert!(a.len() == n * n, "a must be n x n");
    let zero = Complex::new(E::ZERO, E::ZERO);
    let mut h = a.to_vec();
    // Householder Hessenberg reduction.
    let mut v = vec![zero; n];
    for k in 0..n.saturating_sub(2) {
        let len = n - k - 1;
        let mut scale = E::ZERO;
        for i in 0..len {
            scale = max(scale, cabs(h[(k + 1 + i) * n + k]));
        }
        if scale == E::ZERO {
            continue;
        }
        let mut norm2 = E::ZERO;
        for i in 0..len {
            let x = h[(k + 1 + i) * n + k] * (E::ONE / scale);
            v[i] = x;
            norm2 = x.re.mul_add(x.re, x.im.mul_add(x.im, norm2));
        }
        let norm = norm2.scalar_sqrt();
        let m0 = cabs(v[0]);
        // alpha = -e^{i arg x0} |x|; v = x - alpha e_0; v^H v = 2 (|x|^2 + |x0| |x|).
        let phase = if m0 == E::ZERO { Complex::new(E::ONE, E::ZERO) } else { v[0] * (E::ONE / m0) };
        v[0] += phase * norm;
        let vtv = (norm2 + m0 * norm) * (E::ONE + E::ONE);
        let beta = (E::ONE + E::ONE) / vtv;
        // Left: rows k + 1.., columns k..; d = v^H h[:, j].
        for j in k..n {
            let mut d = zero;
            for i in 0..len {
                d += v[i].conj() * h[(k + 1 + i) * n + j];
            }
            let d = d * beta;
            for i in 0..len {
                let idx = (k + 1 + i) * n + j;
                h[idx] -= v[i] * d;
            }
        }
        // Right: all rows, columns k + 1..; d = h[i, :] v.
        for i in 0..n {
            let mut d = zero;
            for j in 0..len {
                d += h[i * n + k + 1 + j] * v[j];
            }
            let d = d * beta;
            for j in 0..len {
                let idx = i * n + k + 1 + j;
                h[idx] -= d * v[j].conj();
            }
        }
        for i in 1..len {
            h[(k + 1 + i) * n + k] = zero;
        }
    }
    let at = |i: usize, j: usize| i * n + j;
    let mut out = vec![zero; n];
    let eps = E::EPSILON;
    let mut hi = n as isize - 1;
    let mut its = 0usize;
    while hi >= 0 {
        let hu = hi as usize;
        let mut l = hu;
        while l > 0 {
            let s = cabs1(h[at(l - 1, l - 1)]) + cabs1(h[at(l, l)]);
            if cabs1(h[at(l, l - 1)]) <= eps * s {
                h[at(l, l - 1)] = zero;
                break;
            }
            l -= 1;
        }
        if l == hu {
            out[hu] = h[at(hu, hu)];
            hi -= 1;
            its = 0;
            continue;
        }
        if its == 30 {
            return Err(NoConvergence);
        }
        let mu = if its == 10 || its == 20 {
            let c = h[at(hu, hu - 1)];
            h[at(hu, hu)] + Complex::new(E::from_ratio(3, 4) * (abs(c.re) + abs(c.im)), E::ZERO)
        } else {
            let (aa, b, c, d) = (h[at(hu - 1, hu - 1)], h[at(hu - 1, hu)], h[at(hu, hu - 1)], h[at(hu, hu)]);
            let p = (aa - d) * E::FRAC_1_2;
            let bc = b * c;
            let mut s = csqrt(p * p + bc);
            if p.re * s.re + p.im * s.im < E::ZERO {
                s = -s;
            }
            let den = p + s;
            if den.re == E::ZERO && den.im == E::ZERO { d } else { d - cdiv(bc, den) }
        };
        its += 1;
        // Bulge chase on the active block l..=hu.
        for k in l..hu {
            let (x, y) = if k == l {
                (h[at(l, l)] - mu, h[at(l + 1, l)])
            } else {
                (h[at(k, k - 1)], h[at(k + 1, k - 1)])
            };
            let (mx, my) = (cabs(x), cabs(y));
            let norm = if mx >= my {
                if mx == E::ZERO {
                    continue;
                }
                let r = my / mx;
                mx * r.mul_add(r, E::ONE).scalar_sqrt()
            } else {
                let r = mx / my;
                my * r.mul_add(r, E::ONE).scalar_sqrt()
            };
            // G = [[c, s], [-conj(s), c]] with G [x; y] = [r; 0].
            let (c, s) = if mx == E::ZERO {
                (E::ZERO, Complex::new(E::ONE, E::ZERO))
            } else {
                let alpha = x * (E::ONE / mx);
                (mx / norm, alpha * y.conj() * (E::ONE / norm))
            };
            let first = if k == l { l } else { k - 1 };
            for j in first..=hu {
                let (u, w) = (h[at(k, j)], h[at(k + 1, j)]);
                h[at(k, j)] = u * c + s * w;
                h[at(k + 1, j)] = w * c - s.conj() * u;
            }
            let last = if k + 2 < hu { k + 2 } else { hu };
            for i in l..=last {
                let (u, w) = (h[at(i, k)], h[at(i, k + 1)]);
                h[at(i, k)] = u * c + w * s.conj();
                h[at(i, k + 1)] = w * c - u * s;
            }
            if k > l {
                h[at(k + 1, k - 1)] = zero;
            }
        }
    }
    Ok(out)
}

/// The least-squares solution `X` (`n x k`, row-major) of `$\min \lVert A X - B
/// \rVert_F$` for `A` `m x n` with `m >= n` and full column rank, and `B` `m x k`, by
/// Householder QR (G. H. Golub, "Numerical methods for solving linear least squares
/// problems", Numer. Math. 7, 1965). A rank-deficient `A` gives non-finite entries.
///
/// # Panics
///
/// If `m < n`, `a.len() != m * n` or `b.len() != m * k`.
pub fn lstsq<E: FloatElement + ScalarMath>(a: &[E], m: usize, n: usize, b: &[E], k: usize) -> Vec<E> {
    assert!(m >= n && a.len() == m * n && b.len() == m * k, "need m >= n, a m x n and b m x k");
    let mut a = a.to_vec();
    let mut b = b.to_vec();
    let mut v = vec![E::ZERO; m];
    let mut diag = vec![E::ZERO; n];
    for j in 0..n {
        let len = m - j;
        let mut scale = E::ZERO;
        for i in j..m {
            scale = max(scale, abs(a[i * n + j]));
        }
        if scale == E::ZERO {
            diag[j] = E::ZERO;
            continue;
        }
        let mut norm2 = E::ZERO;
        for i in 0..len {
            v[i] = a[(j + i) * n + j] / scale;
            norm2 = v[i].mul_add(v[i], norm2);
        }
        let alpha = -sign(norm2.scalar_sqrt(), v[0]);
        let vtv = (norm2 - alpha * v[0]) * (E::ONE + E::ONE);
        v[0] = v[0] - alpha;
        diag[j] = alpha * scale;
        if vtv == E::ZERO {
            continue;
        }
        let beta = (E::ONE + E::ONE) / vtv;
        for c in j + 1..n {
            let mut d = E::ZERO;
            for i in 0..len {
                d = v[i].mul_add(a[(j + i) * n + c], d);
            }
            let d = d * beta;
            for i in 0..len {
                let idx = (j + i) * n + c;
                a[idx] = (-d).mul_add(v[i], a[idx]);
            }
        }
        for c in 0..k {
            let mut d = E::ZERO;
            for i in 0..len {
                d = v[i].mul_add(b[(j + i) * k + c], d);
            }
            let d = d * beta;
            for i in 0..len {
                let idx = (j + i) * k + c;
                b[idx] = (-d).mul_add(v[i], b[idx]);
            }
        }
    }
    // Back substitution with R (diagonal in `diag`, strict upper part in `a`).
    let mut x = vec![E::ZERO; n * k];
    for c in 0..k {
        for j in (0..n).rev() {
            let mut s = b[j * k + c];
            for i in j + 1..n {
                s = (-a[j * n + i]).mul_add(x[i * k + c], s);
            }
            x[j * k + c] = s / diag[j];
        }
    }
    x
}

/// [`lstsq`] for complex `A` (`m x n`, `m >= n`, full column rank) and `B` (`m x k`):
/// the real problem `$\begin{pmatrix} A_r & -A_i \\ A_i & A_r \end{pmatrix}
/// \begin{pmatrix} X_r \\ X_i \end{pmatrix} = \begin{pmatrix} B_r \\ B_i \end{pmatrix}$`
/// has the same residual norm, so its least-squares solution is the complex one.
///
/// # Panics
///
/// If `m < n`, `a.len() != m * n` or `b.len() != m * k`.
pub fn lstsq_complex<E: FloatElement + ScalarMath + RealValue>(
    a: &[Complex<E>],
    m: usize,
    n: usize,
    b: &[Complex<E>],
    k: usize,
) -> Vec<Complex<E>> {
    assert!(m >= n && a.len() == m * n && b.len() == m * k, "need m >= n, a m x n and b m x k");
    let (m2, n2) = (2 * m, 2 * n);
    let mut ar = vec![E::ZERO; m2 * n2];
    let mut br = vec![E::ZERO; m2 * k];
    for i in 0..m {
        for j in 0..n {
            let v = a[i * n + j];
            ar[i * n2 + j] = v.re;
            ar[i * n2 + n + j] = -v.im;
            ar[(m + i) * n2 + j] = v.im;
            ar[(m + i) * n2 + n + j] = v.re;
        }
        for c in 0..k {
            br[i * k + c] = b[i * k + c].re;
            br[(m + i) * k + c] = b[i * k + c].im;
        }
    }
    let xr = lstsq(&ar, m2, n2, &br, k);
    let mut x = vec![Complex::new(E::ZERO, E::ZERO); n * k];
    for j in 0..n {
        for c in 0..k {
            x[j * k + c] = Complex::new(xr[j * k + c], xr[(n + j) * k + c]);
        }
    }
    x
}

/// The `count` largest eigenvalues (decreasing) and orthonormal eigenvectors (rows of
/// `n`) of the Hermitian `n x n` matrix `a` (row-major, only the lower triangle
/// read): complex Householder reduction to a Hermitian tridiagonal matrix, a diagonal
/// unitary scaling that makes its off-diagonal real and nonnegative, the real symmetric
/// tridiagonal problem by [`eigh_tridiagonal_top`](super::eigh_tridiagonal_top), and both
/// transformations applied back to the vectors. The
/// accuracy is that of [`eigh_top`](super::eigh_top).
///
/// # Panics
///
/// If `a` is not `n x n` or `count > n`.
pub fn eigh_top_complex<E: FloatElement + ScalarMath + RealValue>(
    a: &[Complex<E>],
    n: usize,
    count: usize,
) -> (Vec<E>, Vec<Complex<E>>) {
    assert!(a.len() == n * n && count <= n && n > 0, "a must be n x n and count <= n");
    let zero = Complex::new(E::ZERO, E::ZERO);
    let two = E::ONE + E::ONE;
    // Full Hermitian copy from the lower triangle.
    let mut m = vec![zero; n * n];
    for i in 0..n {
        for j in 0..=i {
            m[i * n + j] = a[i * n + j];
            m[j * n + i] = a[i * n + j].conj();
        }
    }
    // Squared entries leave the range long before the entries do.
    let mut parts: Vec<E> = m.iter().flat_map(|z| [z.re, z.im]).collect();
    let (undo, scalings) = pow2_normalize(&mut parts);
    for (z, p) in m.iter_mut().zip(parts.chunks_exact(2)) {
        *z = Complex::new(p[0], p[1]);
    }
    // Householder vectors (unit, acting on entries k + 1..n); H = I - 2 v v^H.
    let mut reflectors: Vec<Vec<Complex<E>>> = Vec::new();
    for k in 0..n.saturating_sub(2) {
        let len = n - k - 1;
        let mut v: Vec<Complex<E>> = (0..len).map(|i| m[(k + 1 + i) * n + k]).collect();
        let norm = v.iter().fold(E::ZERO, |s, z| z.re.mul_add(z.re, z.im.mul_add(z.im, s))).scalar_sqrt();
        let m0 = cabs(v[0]);
        if norm == E::ZERO || v.iter().skip(1).all(|z| z.re == E::ZERO && z.im == E::ZERO) {
            reflectors.push(Vec::new());
            continue;
        }
        let phase = if m0 == E::ZERO { Complex::new(E::ONE, E::ZERO) } else { v[0] * (E::ONE / m0) };
        // alpha = -phase |x|; v = x - alpha e_0.
        v[0] += phase * norm;
        let vn = v.iter().fold(E::ZERO, |s, z| z.re.mul_add(z.re, z.im.mul_add(z.im, s))).scalar_sqrt();
        for z in &mut v {
            *z *= E::ONE / vn;
        }
        // p = A_sub v, K = v^H p (real), q = p - K v, A_sub -= 2 (v q^H + q v^H).
        let mut p = vec![zero; len];
        for i in 0..len {
            let mut s = zero;
            for j in 0..len {
                s += m[(k + 1 + i) * n + k + 1 + j] * v[j];
            }
            p[i] = s;
        }
        let mut kk = zero;
        for i in 0..len {
            kk += v[i].conj() * p[i];
        }
        let q: Vec<Complex<E>> = p.iter().zip(&v).map(|(&pi, &vi)| pi - vi * kk.re).collect();
        for i in 0..len {
            for j in 0..len {
                let idx = (k + 1 + i) * n + k + 1 + j;
                m[idx] -= (v[i] * q[j].conj() + q[i] * v[j].conj()) * two;
            }
        }
        // Column k below the diagonal becomes alpha e_0.
        let alpha = -(phase * norm);
        m[(k + 1) * n + k] = alpha;
        m[k * n + k + 1] = alpha.conj();
        for i in 1..len {
            m[(k + 1 + i) * n + k] = zero;
            m[k * n + k + 1 + i] = zero;
        }
        reflectors.push(v);
    }
    // D^H T D with d_0 = 1, d_{k+1} = d_k e_k / |e_k| makes the off-diagonal |e_k|.
    let diag: Vec<E> = (0..n).map(|i| m[i * n + i].re).collect();
    let mut off = vec![E::ZERO; n.saturating_sub(1)];
    let mut d = vec![Complex::new(E::ONE, E::ZERO); n];
    for k in 0..n.saturating_sub(1) {
        let e = m[(k + 1) * n + k];
        let r = cabs(e);
        off[k] = r;
        d[k + 1] = if r == E::ZERO { d[k] } else { d[k] * e * (E::ONE / r) };
    }
    let mut eig = super::eigh_tridiagonal_top(&diag, &off, count);
    for v in &mut eig.values {
        for _ in 0..scalings {
            *v = *v * undo;
        }
    }
    let mut out: Vec<Complex<E>> = Vec::with_capacity(count * n);
    for c in 0..count {
        let y = &eig.vectors[c * n..(c + 1) * n];
        let mut w: Vec<Complex<E>> = y.iter().zip(&d).map(|(&yi, &di)| di * yi).collect();
        // Q w with Q = H_0 H_1 ...: the last reflection applies first.
        for (k, v) in reflectors.iter().enumerate().rev() {
            if v.is_empty() {
                continue;
            }
            let mut dot = zero;
            for (vi, wi) in v.iter().zip(&w[k + 1..]) {
                dot += vi.conj() * *wi;
            }
            let dot = dot * two;
            for (wi, &vi) in w[k + 1..].iter_mut().zip(v) {
                *wi -= vi * dot;
            }
        }
        out.extend(w);
    }
    (eig.values, out)
}
