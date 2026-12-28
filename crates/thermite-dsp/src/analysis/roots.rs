//! Roots of polynomials with real or complex coefficients: the Aberth-Ehrlich
//! simultaneous iteration from Newton-polygon starting points.

use alloc::vec;
use alloc::vec::Vec;

use thermite::math::ScalarMath;
use thermite::prelude::*;
use thermite_complex::{Complex, RealValue};

use super::linalg::{abs, cabs, cdiv};

/// `$e^{2\pi i t}$`.
#[inline(always)]
#[thermite::no_panic]
fn cis_turns<E: FloatElement + ScalarMath + RealValue>(t: E) -> Complex<E> {
    let a = t + t;
    Complex::new(a.scalar_cos_pi(), a.scalar_sin_pi())
}

/// Every root of the polynomial with real coefficients `coeffs`, highest power first
/// (`$p(z) = c_0 z^n + c_1 z^{n-1} + \dots + c_n$`, the convention of `numpy.roots`), each
/// listed as often as its multiplicity. Complex roots come in exact conjugate pairs and
/// real roots have a zero imaginary part. The order is unspecified.
///
/// The roots are those of [`poly_roots_complex`]. A root is then declared real when the
/// conjugate of no other root lies nearer to it than its own conjugate, and each
/// remaining root is paired with the root nearest its conjugate and the pair is averaged
/// into an exact conjugate pair.
///
/// # Panics
///
/// If every coefficient is zero.
pub fn poly_roots<E: FloatElement + ScalarMath + RealValue>(coeffs: &[E]) -> Vec<Complex<E>> {
    let c: Vec<Complex<E>> = coeffs.iter().map(|&a| Complex::new(a, E::ZERO)).collect();
    let mut z = poly_roots_complex(&c);
    let n = z.len();
    let mut done = vec![false; n];
    // Most nearly real first, so a real root is not taken as some other root's partner.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| abs(z[i].im).partial_cmp(&abs(z[j].im)).unwrap_or(core::cmp::Ordering::Equal));
    for &i in &order {
        if done[i] {
            continue;
        }
        done[i] = true;
        let zi = z[i];
        let self_dist = abs(zi.im) + abs(zi.im);
        let mut best: Option<(usize, E)> = None;
        for j in 0..n {
            if done[j] {
                continue;
            }
            let d = cabs(z[j] - zi.conj());
            if best.is_none_or(|(_, bd)| d < bd) {
                best = Some((j, d));
            }
        }
        match best {
            Some((j, d)) if d < self_dist => {
                done[j] = true;
                let w = (zi + z[j].conj()) * E::FRAC_1_2;
                // Upper half-plane member first.
                let w = if w.im < E::ZERO { w.conj() } else { w };
                z[i] = w;
                z[j] = w.conj();
            }
            _ => z[i] = Complex::new(zi.re, E::ZERO),
        }
    }
    z
}

/// Every root of the polynomial with complex coefficients `coeffs`, highest power first
/// (`$p(z) = c_0 z^n + \dots + c_n$`), each listed as often as its multiplicity, in no
/// particular order. Leading zero coefficients lower the degree, and trailing zeros give
/// exact zero roots.
///
/// The Aberth-Ehrlich iteration (O. Aberth, "Iteration methods for finding all zeros of
/// a polynomial simultaneously", Math. Comp. 27(122), 1973; L. W. Ehrlich, "A modified
/// Newton method for polynomials", Commun. ACM 10(2), 1967) updates every approximation
/// `$z_i$` by
///
/// ```math
/// z_i \leftarrow z_i - \frac{N_i}{1 - N_i \sum_{j \ne i} (z_i - z_j)^{-1}},
/// \qquad N_i = \frac{p(z_i)}{p'(z_i)},
/// ```
///
/// in place (Gauss-Seidel order), which converges cubically to simple roots. The starting
/// points lie on circles whose radii come from the upper convex hull of the points
/// `$(k, \ln|c_{n-k}|)$` (the Newton polygon), and an approximation stops when `$|p(z_i)|$`
/// is below the rounding error bound of its Horner evaluation, `$4 n \varepsilon \sum_k
/// |c_{n-k}| |z_i|^k$`, after one final correction (D. A. Bini, "Numerical computation of
/// polynomial zeros by means of Aberth's method", Numer. Algorithms 13, 1996, which also
/// evaluates the reversed polynomial at `$1/z$` outside the unit disc, as here, to avoid
/// overflow). That result is backward stable: each root is an exact root of a polynomial
/// whose coefficients differ from `coeffs` by at most about `$6 n \varepsilon$`
/// relatively, so its error is at most that times the root's condition number `$\kappa =
/// \sum_k |c_{n-k}| |z|^k / |p'(z)|$`.
///
/// Each root is then polished by up to four Newton steps with `p` evaluated by the
/// compensated Horner scheme (as accurate as Horner in twice the precision), kept while
/// the backward error decreases. A simple root whose Aberth error is well inside its
/// Newton basin ends up accurate to about `$\varepsilon |z| + (2 n \varepsilon)^2
/// \kappa$`: full precision unless `$\kappa$` approaches `$1 / (n^2 \varepsilon)$`.
/// Clustered or multiple roots stay limited by their conditioning (an `m`-fold root is
/// found to about `$\varepsilon^{1/m}$`), and a polynomial given by rounded coefficients
/// has roots only as accurate as the rounding allows. A NaN or infinite coefficient
/// (after the leading and trailing zeros) makes every nonzero root NaN.
///
/// # Panics
///
/// If every coefficient is zero.
pub fn poly_roots_complex<E: FloatElement + ScalarMath + RealValue>(coeffs: &[Complex<E>]) -> Vec<Complex<E>> {
    let zero = Complex::new(E::ZERO, E::ZERO);
    let is_zero = |c: &Complex<E>| c.re == E::ZERO && c.im == E::ZERO;
    let first = coeffs.iter().position(|c| !is_zero(c)).expect("the zero polynomial has no isolated roots");
    let last = coeffs.iter().rposition(|c| !is_zero(c)).unwrap();
    let zero_roots = coeffs.len() - 1 - last;
    // Ascending powers: a[k] multiplies z^k.
    let a: Vec<Complex<E>> = coeffs[first..=last].iter().rev().copied().collect();
    let n = a.len() - 1;
    let mut roots = Vec::with_capacity(n + zero_roots);
    // `x - x` is 0 exactly when `x` is finite (NaN for infinities and NaN).
    let finite = |x: E| x - x == E::ZERO;
    if a.iter().any(|c| !(finite(c.re) && finite(c.im))) {
        // No roots to find: every nonzero root is NaN.
        let nan = E::ZERO / E::ZERO;
        roots.resize(n, Complex::new(nan, nan));
    } else if n == 1 {
        roots.push(-cdiv(a[0], a[1]));
    } else if n > 1 {
        let mut z = aberth(&a);
        for zi in &mut z {
            *zi = polish(&a, *zi);
        }
        roots.extend(z);
    }
    roots.resize(n + zero_roots, zero);
    roots
}

/// `(s, e)` with `s = fl(a + b)` and `a + b = s + e` exactly (Knuth's TwoSum).
#[inline(always)]
#[thermite::no_panic]
fn two_sum<E: FloatElement>(a: E, b: E) -> (E, E) {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}

/// `(p, e)` with `p = fl(a b)` and `a b = p + e` exactly (one fused multiply-add).
#[inline(always)]
#[thermite::no_panic]
fn two_prod<E: FloatElement>(a: E, b: E) -> (E, E) {
    let p = a * b;
    (p, a.mul_add(b, -p))
}

/// `p(x)`, `p'(x)` and the scale `$\sum_k |c_k| |x|^k$`, with `p(x)` by the compensated
/// Horner scheme (S. Graillat, Ph. Langlois and N. Louvet, "Compensated Horner scheme",
/// Research report RR2005-04, Univ. Perpignan, 2005; complex form by S. Graillat and V.
/// Menissier-Morain, "Accurate summation, dot product and polynomial evaluation in
/// complex floating point arithmetic", Inf. Comput. 216, 2012): as accurate as Horner in
/// twice the working precision. `coef(k)` is the coefficient of `$x^{n-k}$`.
#[inline(always)]
fn horner_comp<E: FloatElement + ScalarMath + RealValue>(
    n: usize,
    coef: impl Fn(usize) -> Complex<E>,
    x: Complex<E>,
    moduli: impl Fn(usize) -> E,
) -> (Complex<E>, Complex<E>, E) {
    let r = cabs(x);
    let mut s = coef(0);
    let mut d = Complex::new(E::ZERO, E::ZERO);
    let mut c = Complex::new(E::ZERO, E::ZERO);
    let mut scale = moduli(0);
    for k in 1..=n {
        d = d * x + s;
        // s x exactly as (pr + i pi) + err.
        let (p1, e1) = two_prod(s.re, x.re);
        let (p2, e2) = two_prod(s.im, x.im);
        let (p3, e3) = two_prod(s.re, x.im);
        let (p4, e4) = two_prod(s.im, x.re);
        let (pr, f1) = two_sum(p1, -p2);
        let (pi, f2) = two_sum(p3, p4);
        let ak = coef(k);
        let (sr, g1) = two_sum(pr, ak.re);
        let (si, g2) = two_sum(pi, ak.im);
        let err = Complex::new((e1 - e2) + f1 + g1, (e3 + e4) + f2 + g2);
        c = c * x + err;
        s = Complex::new(sr, si);
        scale = scale.mul_add(r, moduli(k));
    }
    (s + c, d, scale)
}

/// Newton steps on one root with the compensated residual, kept while the backward error
/// `$|p(z)| / \sum_k |c_k| |z|^k$` decreases (the reversed polynomial at `$1/z$` outside
/// the unit disc).
fn polish<E: FloatElement + ScalarMath + RealValue>(a: &[Complex<E>], z0: Complex<E>) -> Complex<E> {
    let n = a.len() - 1;
    let nf = E::from_int(n as thermite::LargeInt);
    let one = Complex::new(E::ONE, E::ZERO);
    let eval = |z: Complex<E>| -> (Complex<E>, E) {
        if cabs(z) <= E::ONE {
            let (p, dp, s) = horner_comp(n, |k| a[n - k], z, |k| cabs(a[n - k]));
            if p.re == E::ZERO && p.im == E::ZERO {
                return (Complex::new(E::ZERO, E::ZERO), E::ZERO);
            }
            (cdiv(p, dp), cabs(p) / s)
        } else {
            let y = cdiv(one, z);
            let (q, dq, s) = horner_comp(n, |k| a[k], y, |k| cabs(a[k]));
            if q.re == E::ZERO && q.im == E::ZERO {
                return (Complex::new(E::ZERO, E::ZERO), E::ZERO);
            }
            let den = y * (Complex::new(nf, E::ZERO) - y * cdiv(dq, q));
            (cdiv(one, den), cabs(q) / s)
        }
    };
    let (mut z, (mut step, mut berr)) = (z0, eval(z0));
    for _ in 0..4 {
        if berr == E::ZERO {
            break;
        }
        let zn = z - step;
        let (sn, bn) = eval(zn);
        if bn.partial_cmp(&berr) != Some(core::cmp::Ordering::Less) {
            break;
        }
        (z, step, berr) = (zn, sn, bn);
    }
    z
}

/// Starting points from the Newton polygon (Bini 1996, section 4).
fn starting_points<E: FloatElement + ScalarMath + RealValue>(a: &[Complex<E>]) -> Vec<Complex<E>> {
    let n = a.len() - 1;
    let lg: Vec<Option<E>> = a
        .iter()
        .map(|&c| {
            let m = cabs(c);
            if m > E::ZERO { Some(m.scalar_ln()) } else { None }
        })
        .collect();
    // Upper convex hull of (k, lg[k]) by the monotone chain.
    let mut hull: Vec<usize> = Vec::new();
    for k in 0..=n {
        let Some(yk) = lg[k] else { continue };
        while hull.len() >= 2 {
            let (i, j) = (hull[hull.len() - 2], hull[hull.len() - 1]);
            let (yi, yj) = (lg[i].unwrap(), lg[j].unwrap());
            let (xi, xj, xk) = (
                E::from_int(i as thermite::LargeInt),
                E::from_int(j as thermite::LargeInt),
                E::from_int(k as thermite::LargeInt),
            );
            // Pop j unless it lies strictly above the chord from i to k.
            if (yj - yi) * (xk - xi) <= (yk - yi) * (xj - xi) {
                hull.pop();
            } else {
                break;
            }
        }
        hull.push(k);
    }
    let mut z = Vec::with_capacity(n);
    let nf = E::from_int(n as thermite::LargeInt);
    // An offset off the real axis, so real-coefficient starts are not symmetric.
    let sigma = E::from_ratio(7, 10);
    for w in hull.windows(2) {
        let (i, j) = (w[0], w[1]);
        let m = j - i;
        let mf = E::from_int(m as thermite::LargeInt);
        let u = ((lg[i].unwrap() - lg[j].unwrap()) / mf).scalar_exp();
        for q in 0..m {
            let t = E::from_int(q as thermite::LargeInt) / mf + E::from_int(i as thermite::LargeInt) / nf + sigma / nf;
            z.push(cis_turns(t) * u);
        }
    }
    z
}

/// The Aberth-Ehrlich iteration on a polynomial of degree at least 2 with nonzero
/// leading and constant coefficients (ascending powers).
///
/// The first pass evaluates `p` by Horner's rule and stops each approximation at that
/// rule's rounding level. The second continues from there with the compensated Horner
/// scheme, stopping at its own rounding level `$4 (2 n \varepsilon)^2 \sum_k |c_k|
/// |z|^k$` or once the Newton correction is below `$2 \varepsilon |z|$`.
fn aberth<E: FloatElement + ScalarMath + RealValue>(a: &[Complex<E>]) -> Vec<Complex<E>> {
    let mut z = starting_points(a);
    aberth_pass(a, &mut z, false);
    aberth_pass(a, &mut z, true);
    z
}

fn aberth_pass<E: FloatElement + ScalarMath + RealValue>(a: &[Complex<E>], z: &mut [Complex<E>], compensated: bool) {
    let n = a.len() - 1;
    let nf = E::from_int(n as thermite::LargeInt);
    let moduli: Vec<E> = a.iter().map(|&c| cabs(c)).collect();
    let tol = E::from_int(4) * nf * E::EPSILON;
    let g = (nf + nf) * E::EPSILON;
    let tol_c = E::from_int(4) * g * g;
    let one = Complex::new(E::ONE, E::ZERO);
    let mut converged = vec![false; n];
    let max_iter = 100 + 10 * n;
    for _ in 0..max_iter {
        let mut all = true;
        for i in 0..n {
            if converged[i] {
                continue;
            }
            let zi = z[i];
            let r = cabs(zi);
            // Newton correction p / p' and whether p(z) is at the rounding level.
            let (newton, small) = if compensated {
                let (v, dv, s, ratio) = if r <= E::ONE {
                    let (p, dp, s) = horner_comp(n, |k| a[n - k], zi, |k| moduli[n - k]);
                    (p, dp, s, None)
                } else {
                    let y = cdiv(one, zi);
                    let (q, dq, s) = horner_comp(n, |k| a[k], y, |k| moduli[k]);
                    (q, dq, s, Some(y))
                };
                if v.re == E::ZERO && v.im == E::ZERO {
                    (v, true)
                } else {
                    let newton = match ratio {
                        None => cdiv(v, dv),
                        Some(y) => cdiv(one, y * (Complex::new(nf, E::ZERO) - y * cdiv(dv, v))),
                    };
                    let tiny = cabs(newton) <= (E::EPSILON + E::EPSILON) * r;
                    (newton, tiny || cabs(v) <= tol_c * s)
                }
            } else if r <= E::ONE {
                let (mut p, mut dp) = (a[n], Complex::new(E::ZERO, E::ZERO));
                let mut s = moduli[n];
                for k in (0..n).rev() {
                    dp = dp * zi + p;
                    p = p * zi + a[k];
                    s = s.mul_add(r, moduli[k]);
                }
                let small = cabs(p) <= tol * s;
                if p.re == E::ZERO && p.im == E::ZERO {
                    (p, true)
                } else {
                    (cdiv(p, dp), small)
                }
            } else {
                // p(z) = z^n q(1/z) with q's coefficients reversed:
                // p / p' = 1 / (y (n - y q'(y) / q(y))), y = 1 / z.
                let y = cdiv(Complex::new(E::ONE, E::ZERO), zi);
                let ry = E::ONE / r;
                let (mut q, mut dq) = (a[0], Complex::new(E::ZERO, E::ZERO));
                let mut s = moduli[0];
                for k in 1..=n {
                    dq = dq * y + q;
                    q = q * y + a[k];
                    s = s.mul_add(ry, moduli[k]);
                }
                let small = cabs(q) <= tol * s;
                if q.re == E::ZERO && q.im == E::ZERO {
                    (q, true)
                } else {
                    let ratio = y * cdiv(dq, q);
                    let den = y * (Complex::new(nf, E::ZERO) - ratio);
                    (cdiv(Complex::new(E::ONE, E::ZERO), den), small)
                }
            };
            let mut sum = Complex::new(E::ZERO, E::ZERO);
            for j in 0..n {
                if j != i {
                    sum += cdiv(Complex::new(E::ONE, E::ZERO), zi - z[j]);
                }
            }
            let den = Complex::new(E::ONE, E::ZERO) - newton * sum;
            let step = cdiv(newton, den);
            if step.re - step.re == E::ZERO && step.im - step.im == E::ZERO {
                z[i] = zi - step;
            }
            if small {
                converged[i] = true;
            } else {
                all = false;
            }
        }
        if all {
            break;
        }
    }
}
