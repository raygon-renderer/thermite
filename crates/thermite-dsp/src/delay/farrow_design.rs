//! Farrow designs beyond plain least squares: sample pass-through constraints and the
//! minimax (Chebyshev) criterion.

// `!(x > 0)` deliberately also catches NaN.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use alloc::vec;
use alloc::vec::Vec;

use thermite::math::ScalarMath;
use thermite::prelude::*;

use super::farrow::{FarrowCoefs, cholesky, moments, solve};

#[inline(always)]
#[thermite::no_panic]
pub(super) fn int_e<E: FloatElement>(n: usize) -> E {
    E::from_int(n as thermite::LargeInt)
}

/// The tap each pass-through delay lands on, checking that `$c + \mu$` is a tap index
/// for every `$\mu$` (`$c = (\text{taps} - 1) / 2$`), the delays are distinct, and there
/// are at most `degree + 1` of them.
pub(super) fn pass_through_taps<E: FloatElement>(taps: usize, degree: usize, pass_through: &[E]) -> Vec<usize> {
    assert!(pass_through.len() <= degree + 1, "more pass-through delays than coefficients per tap");
    let centre = int_e::<E>(taps - 1) / int_e(2);
    let mut out = Vec::with_capacity(pass_through.len());
    for (k, &mu) in pass_through.iter().enumerate() {
        assert!(mu.abs() <= E::FRAC_1_2, "pass-through delay outside [-1/2, 1/2]");
        let tap = (0..taps).find(|&n| int_e::<E>(n) == centre + mu);
        let tap = tap.expect("pass-through delay is not a whole number of samples");
        assert!(!pass_through[..k].contains(&mu), "repeated pass-through delay");
        out.push(tap);
    }
    out
}

/// `$\sum_m C_{n,m} \mu^m$` from `pow` coefficients.
#[inline(always)]
#[thermite::no_panic]
pub(super) fn horner<E: FloatElement>(row: &[E], mu: E) -> E {
    row.iter().rev().fold(E::ZERO, |acc, &v| acc * mu + v)
}

#[thermite::no_panic_all]
impl<E: FloatElement + ScalarMath> FarrowCoefs<E> {
    /// The least-squares Farrow design of [`least_squares`](Self::least_squares) subject
    /// to exact sample pass-through at the local delays `pass_through`: for each
    /// `$\mu_k$` the taps `$h_n(\mu_k)$` are the unit impulse at `$c + \mu_k$`, which
    /// must be a tap index (`$\mu = \pm 1/2$` for an even number of taps, `$\mu = 0$` for
    /// an odd number). Farrow's own design constrains both ends `$\pm 1/2$`, so the
    /// output is continuous when `$\mu$` wraps from one end of its range to the other
    /// and the integer part of the delay moves by a sample (C. W. Farrow, "A continuously
    /// variable digital delay element", Proc. IEEE ISCAS 1988, eq. 5). An odd design
    /// constrained at `$\mu = 0$` reproduces the input exactly at whole-sample delays.
    ///
    /// The constraints act on each tap's polynomial separately (`$C_n V = e_n$`, the
    /// columns of `V` the powers of the `$\mu_k$`) and the Gram matrix of the
    /// least-squares problem is the Kronecker product `$K \otimes M$` (Toeplitz sinc
    /// Gram in frequency, moments in `$\mu$`), so the Lagrange conditions give the
    /// constrained optimum in closed form from the unconstrained one `$C_0$`:
    ///
    /// ```math
    /// C = C_0 + (E - C_0 V) (V^T M^{-1} V)^{-1} V^T M^{-1},
    /// ```
    ///
    /// independent of `K`. With no delays listed this is
    /// [`least_squares`](Self::least_squares).
    ///
    /// # Panics
    ///
    /// As [`least_squares`](Self::least_squares), and if a delay is outside `[-1/2,
    /// 1/2]`, does not put `$c + \mu$` on a tap, is repeated, or there are more than
    /// `degree + 1` of them.
    #[may_panic]
    pub fn constrained_least_squares(taps: usize, degree: usize, passband: E, sample_rate: E, pass_through: &[E]) -> Self {
        let tap_of = pass_through_taps(taps, degree, pass_through);
        let mut d = Self::least_squares(taps, degree, passband, sample_rate);
        let p = pass_through.len();
        if p == 0 {
            return d;
        }
        let pow = degree + 1;
        let mut m = moments::<E>(pow);
        cholesky(&mut m, pow);
        // Y = M^-1 V, column k (contiguous) = M^-1 (1, mu_k, mu_k^2, ...).
        let mut y = vec![E::ZERO; p * pow];
        for (k, &mu) in pass_through.iter().enumerate() {
            let col = &mut y[k * pow..][..pow];
            let mut v = E::ONE;
            for c in col.iter_mut() {
                *c = v;
                v = v * mu;
            }
            solve(&m, col, pow);
        }
        // S = V^T M^-1 V.
        let mut s = vec![E::ZERO; p * p];
        for a in 0..p {
            for b in 0..p {
                s[a * p + b] = horner(&y[b * pow..][..pow], pass_through[a]);
            }
        }
        cholesky(&mut s, p);
        let mut r = vec![E::ZERO; p];
        for n in 0..taps {
            let row = &mut d.c[n * pow..][..pow];
            for k in 0..p {
                let want = if tap_of[k] == n { E::ONE } else { E::ZERO };
                r[k] = want - horner(row, pass_through[k]);
            }
            solve(&s, &mut r, p);
            for (j, c) in row.iter_mut().enumerate() {
                let mut add = E::ZERO;
                for k in 0..p {
                    add = add + y[k * pow + j] * r[k];
                }
                *c = *c + add;
            }
        }
        d
    }
}

/// A minimax Farrow design: the branch coefficients minimizing the peak complex error
///
/// ```math
/// \max_{\omega, \mu} \Bigl|\sum_{n,m} C_{n,m} \mu^m e^{-j\omega n} - e^{-j\omega (c + \mu)}\Bigr|
/// ```
///
/// over a grid of `band_points` frequencies evenly spaced on `$[0, \omega_p]$` (both
/// ends included) and `delay_points` local delays evenly spaced on `$[-1/2, 1/2]$`,
/// optionally with exact pass-through at whole-sample delays (as
/// [`FarrowCoefs::constrained_least_squares`]). The error is linear in the
/// coefficients, so this is a linear complex Chebyshev problem (H. Johansson and P.
/// Lowenborg, "On the design of adjustable fractional delay FIR filters", IEEE Trans.
/// Circuits and Systems II 50(4), 2003; J. Vesma and T. Saramaki, "Interpolation filters
/// with arbitrary frequency response for all-digital receivers", Proc. IEEE ISCAS 1996).
///
/// [`design`](Self::design) solves it by Lawson's iteratively reweighted least squares
/// (C. L. Lawson, "Contributions to the theory of linear least maximum approximation",
/// Ph.D. thesis, UCLA, 1961; J. R. Rice and K. H. Usow, "The Lawson algorithm and
/// extensions", Math. Comp. 22, 1968), starting from the unweighted (least-squares)
/// design on the grid and multiplying each point's weight by its error modulus. Every
/// iteration certifies itself: with weights `$\lambda \ge 0$` summing to 1, the
/// weighted least-squares error `$(\sum \lambda |E|^2)^{1/2}$` of the weighted optimum is
/// at most the peak error of any coefficients, so it bounds the minimax error from
/// below, while the peak of the current coefficients bounds it from above. Iteration
/// stops when the best peak is within `tolerance` (relative) of the best lower bound.
/// Lawson converges linearly and slowly near the optimum (a relative gap of `1e-3`
/// takes a few hundred iterations). The returned bounds say how close it got.
///
/// Pass-through constraints are built in rather than imposed: each tap's polynomial is
/// its fixed part (the Lagrange basis polynomial through the pass-through delays for the
/// tap a delay lands on, 0 for the others) plus `$\prod_k (\mu - \mu_k)$` times a free
/// polynomial, so they hold to rounding whatever the weights.
///
/// The optimum is for the grid. Between grid points the error can be slightly larger.
/// The normal equations are as ill-conditioned as the least-squares design's: design in
/// `f64`.
#[derive(Debug, Clone, PartialEq)]
pub struct FarrowMinimax<E> {
    /// Taps per branch.
    pub taps: usize,
    /// The branch polynomials' degree.
    pub degree: usize,
    /// Band edge, Hz (below `sample_rate / 2`).
    pub passband: E,
    /// Sample rate, Hz.
    pub sample_rate: E,
    /// Local delays `$\mu$` with exact pass-through (see
    /// [`FarrowCoefs::constrained_least_squares`]), empty for none.
    pub pass_through: Vec<E>,
    /// Frequencies in the grid (at least 2).
    pub band_points: usize,
    /// Local delays in the grid (at least 2, odd puts one at `$\mu = 0$`).
    pub delay_points: usize,
    /// Relative gap between the peak error and its lower bound at which to stop.
    pub tolerance: E,
    /// Iteration limit.
    pub max_iterations: usize,
}

/// The result of [`FarrowMinimax::design`].
#[derive(Debug, Clone, PartialEq)]
pub struct FarrowMinimaxDesign<E> {
    /// The coefficients with the smallest peak error found.
    pub coefs: FarrowCoefs<E>,
    /// Their peak error modulus over the grid.
    pub peak: E,
    /// A lower bound on the minimax error over the grid (for coefficients meeting the
    /// pass-through constraints).
    pub lower_bound: E,
    /// Iterations run: weighted least-squares solves.
    pub iterations: usize,
}

#[thermite::no_panic_all]
impl<E: FloatElement + ScalarMath> FarrowMinimax<E> {
    /// A design over `taps` samples with branch polynomials of `degree` for the band up
    /// to `passband` Hz at `sample_rate`: no pass-through constraints, `16 taps`
    /// frequencies by `8 (degree + 1) + 1` delays, tolerance `1e-3`, at most 1000
    /// iterations.
    #[may_panic]
    pub fn new(taps: usize, degree: usize, passband: E, sample_rate: E) -> Self {
        Self {
            taps,
            degree,
            passband,
            sample_rate,
            pass_through: Vec::new(),
            band_points: 16 * taps,
            delay_points: 8 * (degree + 1) + 1,
            tolerance: E::ONE / int_e(1000),
            max_iterations: 1000,
        }
    }

    /// Runs Lawson's algorithm.
    ///
    /// # Panics
    ///
    /// If `taps < 2`, the passband is not inside `(0, sample_rate / 2]`, a grid has fewer
    /// than 2 points, or the pass-through delays are invalid (as
    /// [`FarrowCoefs::constrained_least_squares`]).
    #[may_panic]
    pub fn design(&self) -> FarrowMinimaxDesign<E> {
        let (taps, pow) = (self.taps, self.degree + 1);
        assert!(taps >= 2, "at least two taps");
        let two = int_e::<E>(2);
        assert!(
            self.passband > E::ZERO && self.passband * two <= self.sample_rate,
            "passband out of range"
        );
        let (nw, nm) = (self.band_points, self.delay_points);
        assert!(nw >= 2 && nm >= 2, "a grid needs at least two points per axis");
        let tap_of = pass_through_taps(taps, self.degree, &self.pass_through);
        let wp = two * E::PI * self.passband / self.sample_rate;
        let centre = int_e::<E>(taps - 1) / two;
        // Constraints by parametrization: a tap's polynomial is its fixed part (the
        // Lagrange basis polynomial of its pass-through delay, or 0) plus pi(mu) g(mu),
        // pi = prod (mu - mu_k), g free of degree `pow - p - 1`. Pass-through then holds
        // by construction, and the weighted problem in g has the same structure with
        // weights pi^2 (Gram) and pi (right side).
        let pass = &self.pass_through;
        let p = pass.len();
        let pf = pow - p;
        let np = taps * pf;
        let sp = if pf > 0 { 2 * pf - 1 } else { 1 };
        let (pi, base) = parametrization(taps, pow, pass, &tap_of);
        let w: Vec<E> = (0..nw).map(|i| wp * int_e(i) / int_e(nw - 1)).collect();
        let mu: Vec<E> = (0..nm).map(|j| int_e::<E>(j) / int_e(nm - 1) - E::FRAC_1_2).collect();
        // cd = cos(w d), cn/sn = cos/sin(w (n - c)) per frequency, cm/sm = cos/sin(w mu)
        // per point, mp = mu^s per delay.
        let mut cd = vec![E::ZERO; nw * taps];
        let mut cn = vec![E::ZERO; nw * taps];
        let mut sn = vec![E::ZERO; nw * taps];
        for i in 0..nw {
            for n in 0..taps {
                cd[i * taps + n] = (w[i] * int_e(n)).scalar_cos();
                let a = w[i] * (int_e::<E>(n) - centre);
                (cn[i * taps + n], sn[i * taps + n]) = (a.scalar_cos(), a.scalar_sin());
            }
        }
        let mut cm = vec![E::ZERO; nw * nm];
        let mut sm = vec![E::ZERO; nw * nm];
        for i in 0..nw {
            for j in 0..nm {
                let a = w[i] * mu[j];
                (cm[i * nm + j], sm[i * nm + j]) = (a.scalar_cos(), a.scalar_sin());
            }
        }
        // mp = mu^s pi(mu) per delay (the right side's weight) and pi(mu)^2 mu^s (the
        // Gram's). fixed = the fixed parts' sum_k ell_k(mu) e^{-j w t_k} enters the right
        // side through cos(w (n - t_k)).
        let mut mp = vec![E::ZERO; nm * sp];
        let mut mq = vec![E::ZERO; nm * sp];
        let mut ellv = vec![E::ZERO; nm * p];
        for j in 0..nm {
            let pij = horner(&pi, mu[j]);
            let mut v = E::ONE;
            for s in 0..sp {
                mp[j * sp + s] = v * pij;
                mq[j * sp + s] = v * pij * pij;
                v = v * mu[j];
            }
            for k in 0..p {
                ellv[j * p + k] = horner(&base[tap_of[k] * pow..][..pow], mu[j]);
            }
        }

        let points = nw * nm;
        let mut lam = vec![E::ONE / int_e(points); points];
        let mut err = vec![E::ZERO; points];
        let mut s_tab = vec![E::ZERO; nm * taps];
        let mut t_tab = vec![E::ZERO; sp * taps];
        let mut r_tab = vec![E::ZERO; nm * taps];
        let mut a = vec![E::ZERO; np * np];
        let mut b = vec![E::ZERO; np];
        let mut h = vec![E::ZERO; taps];
        let mut coef = vec![E::ZERO; taps * pow];

        let mut best = vec![E::ZERO; taps * pow];
        let (mut best_peak, mut best_lower) = (E::ONE / E::ZERO, E::ZERO);
        let mut iterations = 0;
        while iterations < self.max_iterations {
            iterations += 1;
            // Weighted Gram A[(n,i),(n',i')] = sum lam pi^2 mu^(i+i') cos(w (n - n')) and
            // right side b[(n,i)] = sum lam pi mu^i Re((D - fixed) e^{j w n}), D =
            // e^{-j w (c + mu)}.
            s_tab.fill(E::ZERO);
            r_tab.fill(E::ZERO);
            for i in 0..nw {
                for j in 0..nm {
                    let l = lam[i * nm + j];
                    let (c, s) = (cm[i * nm + j], sm[i * nm + j]);
                    for n in 0..taps {
                        s_tab[j * taps + n] = s_tab[j * taps + n] + l * cd[i * taps + n];
                        let mut v = cn[i * taps + n] * c + sn[i * taps + n] * s;
                        for k in 0..p {
                            v = v - ellv[j * p + k] * cd[i * taps + n.abs_diff(tap_of[k])];
                        }
                        r_tab[j * taps + n] = r_tab[j * taps + n] + l * v;
                    }
                }
            }
            t_tab.fill(E::ZERO);
            b.fill(E::ZERO);
            for j in 0..nm {
                for s in 0..sp {
                    for d in 0..taps {
                        t_tab[s * taps + d] = t_tab[s * taps + d] + mq[j * sp + s] * s_tab[j * taps + d];
                    }
                }
                for n in 0..taps {
                    for m in 0..pf {
                        b[n * pf + m] = b[n * pf + m] + mp[j * sp + m] * r_tab[j * taps + n];
                    }
                }
            }
            for n in 0..taps {
                for m in 0..pf {
                    for n2 in 0..taps {
                        let d = n.abs_diff(n2);
                        for m2 in 0..pf {
                            a[(n * pf + m) * np + n2 * pf + m2] = t_tab[(m + m2) * taps + d];
                        }
                    }
                }
            }
            if np > 0 {
                if !cholesky_checked(&mut a, np) {
                    break;
                }
                solve(&a, &mut b, np);
            }
            // Back to the monomial coefficients: fixed part plus pi g.
            coef.copy_from_slice(&base);
            for n in 0..taps {
                for (m, &g) in b[n * pf..][..pf].iter().enumerate() {
                    for (k, &v) in pi.iter().enumerate() {
                        coef[n * pow + m + k] = coef[n * pow + m + k] + g * v;
                    }
                }
            }
            // Errors, peak and the weighted lower bound.
            let (mut peak, mut l2) = (E::ZERO, E::ZERO);
            for j in 0..nm {
                for (n, hn) in h.iter_mut().enumerate() {
                    *hn = horner(&coef[n * pow..][..pow], mu[j]);
                }
                for i in 0..nw {
                    let (mut re, mut im) = (-cm[i * nm + j], -sm[i * nm + j]);
                    for n in 0..taps {
                        re = re + h[n] * cn[i * taps + n];
                        im = im + h[n] * sn[i * taps + n];
                    }
                    let e = (re * re + im * im).scalar_sqrt();
                    err[i * nm + j] = e;
                    if e > peak {
                        peak = e;
                    }
                    l2 = l2 + lam[i * nm + j] * e * e;
                }
            }
            // `peak` skips NaN errors, the weighted sum does not.
            if !(l2 >= E::ZERO) {
                break;
            }
            if peak < best_peak {
                best_peak = peak;
                best.copy_from_slice(&coef);
            }
            // With no free coefficients the one feasible design is optimal.
            let lower = if np == 0 { peak } else { l2.scalar_sqrt() };
            if lower > best_lower {
                best_lower = lower;
            }
            if best_peak <= best_lower * (E::ONE + self.tolerance) {
                break;
            }
            // Lawson's update.
            let mut total = E::ZERO;
            for (l, &e) in lam.iter_mut().zip(&err) {
                *l = *l * e;
                total = total + *l;
            }
            if !(total > E::ZERO) {
                break;
            }
            for l in lam.iter_mut() {
                *l = *l / total;
            }
        }
        FarrowMinimaxDesign {
            coefs: FarrowCoefs {
                taps,
                degree: self.degree,
                c: best,
            },
            peak: best_peak,
            lower_bound: best_lower,
            iterations,
        }
    }
}

/// The pass-through parametrization: `pi = prod_k (mu - mu_k)` and the fixed parts
/// (`taps x pow`, row-major), the Lagrange basis polynomial of each pass-through delay
/// on the tap it lands on and 0 elsewhere.
pub(super) fn parametrization<E: FloatElement>(taps: usize, pow: usize, pass: &[E], tap_of: &[usize]) -> (Vec<E>, Vec<E>) {
    let mut pi = vec![E::ONE];
    for &mk in pass {
        pi = poly_mul(&pi, &[-mk, E::ONE]);
    }
    let mut base = vec![E::ZERO; taps * pow];
    for k in 0..pass.len() {
        let mut ell = vec![E::ONE];
        for (l, &ml) in pass.iter().enumerate() {
            if l != k {
                let s = E::ONE / (pass[k] - ml);
                ell = poly_mul(&ell, &[-ml * s, s]);
            }
        }
        for (m, &v) in ell.iter().enumerate() {
            base[tap_of[k] * pow + m] = v;
        }
    }
    (pi, base)
}

/// The product of two polynomials (coefficients lowest power first).
fn poly_mul<E: FloatElement>(a: &[E], b: &[E]) -> Vec<E> {
    let mut out = vec![E::ZERO; a.len() + b.len() - 1];
    for (i, &x) in a.iter().enumerate() {
        for (j, &y) in b.iter().enumerate() {
            out[i + j] = out[i + j] + x * y;
        }
    }
    out
}

/// [`cholesky`] that reports a non-positive pivot (a singular weighted Gram matrix).
pub(super) fn cholesky_checked<E: FloatElement + ScalarMath>(a: &mut [E], n: usize) -> bool {
    for j in 0..n {
        let mut d = a[j * n + j];
        for k in 0..j {
            d = d - a[j * n + k] * a[j * n + k];
        }
        if !(d > E::ZERO) {
            return false;
        }
        let d = d.scalar_sqrt();
        a[j * n + j] = d;
        for i in j + 1..n {
            let mut s = a[i * n + j];
            for k in 0..j {
                s = s - a[i * n + k] * a[j * n + k];
            }
            a[i * n + j] = s / d;
        }
    }
    true
}
