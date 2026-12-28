//! Linear prediction: autocorrelation and the Levinson-Durbin recursion, Burg's method,
//! and the covariance method.
//!
//! The order-`P` predictor `$\hat x_n = -\sum_{q=1}^{P} a_q x_{n-q}$` that minimizes the
//! squared prediction error solves the Toeplitz normal equations `$\sum_q a_q r_{|i-q|} =
//! -r_i$`, `$i = 1..P$`, in the autocorrelation `r`. Levinson-Durbin solves them in `$O(P^2)$`
//! one order at a time, producing the reflection coefficients `$k_i$` (all `$|k_i| < 1$` for a
//! positive-definite `r`, so `$A(z) = 1 + \sum a_q z^{-q}$` is minimum phase) and the
//! prediction error `$E_i = E_{i-1} (1 - k_i^2)$`.
//!
//! These run at analysis or design time on one signal, in the element type.

use thermite::prelude::*;

/// A linear predictor of order `P`: `$A(z) = 1 + \sum_{q=1}^{P} a_q z^{-q}$`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lpc<E, const P: usize> {
    /// `$a_1 .. a_P$` (`a[q]` multiplies `$z^{-(q+1)}$`).
    pub a: [E; P],
    /// The reflection (PARCOR) coefficients `$k_1 .. k_P$`.
    pub reflection: [E; P],
    /// The final prediction error energy `$E_P$` (in the units of `r[0]`).
    pub error: E,
}

/// `$r_l = \sum_{n \ge l} x_n x_{n-l}$` for `l < r.len()`: the biased (unnormalized)
/// autocorrelation, which keeps the normal equations positive semi-definite.
#[thermite::no_panic]
pub fn autocorrelation<E: FloatElement>(x: &[E], r: &mut [E]) {
    for (lag, out) in r.iter_mut().enumerate() {
        let mut acc = E::ZERO;
        for n in lag..x.len() {
            acc = acc + x[n] * x[n - lag];
        }
        *out = acc;
    }
}

/// Levinson-Durbin on the autocorrelation `r[0..=P]`.
///
/// A zero `r[0]` (silence) gives the all-zero predictor. If rounding drives the error to 0
/// or below at some order (an `r` that is singular or not quite positive definite), the
/// recursion stops there and the higher coefficients stay 0, as libtsp's `SPcorXpc` does.
///
/// # Panics
///
/// If `r` has fewer than `P + 1` lags.
pub fn levinson<E: FloatElement, const P: usize>(r: &[E]) -> Lpc<E, P> {
    assert!(r.len() > P, "levinson needs P + 1 autocorrelation lags");
    let mut lags = [E::ZERO; P];
    lags.copy_from_slice(&r[1..=P]);
    levinson_split(r[0], &lags)
}

/// [`levinson`] with `$r_0$` apart from `lags` `$= r_1 .. r_P$`.
#[thermite::no_panic]
fn levinson_split<E: FloatElement, const P: usize>(r0: E, lags: &[E; P]) -> Lpc<E, P> {
    let mut out = Lpc {
        a: [E::ZERO; P],
        reflection: [E::ZERO; P],
        error: E::ZERO,
    };
    if !positive(r0) {
        return out;
    }
    let mut err = r0;
    for i in 0..P {
        // k = -(r_(i+1) + sum_(q < i) a_q r_(i-q)) / E_i, where r_m is lags[m - 1].
        let mut acc = lags[i];
        // `lags[i - q - 1]` for `q < i` is `lags[..i]` reversed.
        for (&a, &r) in out.a[..i].iter().zip(lags[..i].iter().rev()) {
            acc = acc + a * r;
        }
        let k = -(acc / err);
        let prev = out.a;
        for (a, (&p, &pr)) in out.a[..i].iter_mut().zip(prev[..i].iter().zip(prev[..i].iter().rev())) {
            *a = p + k * pr;
        }
        out.a[i] = k;
        out.reflection[i] = k;
        err = err * (E::ONE - k * k);
        if !positive(err) {
            err = E::ZERO;
            break;
        }
    }
    out.error = err;
    out
}

/// Linear prediction of `x` by the autocorrelation method: [`autocorrelation`] then
/// [`levinson`].
#[thermite::no_panic]
pub fn lpc<E: FloatElement, const P: usize>(x: &[E]) -> Lpc<E, P> {
    let mut r0 = [E::ZERO; 1];
    autocorrelation(x, &mut r0);
    let mut lags = [E::ZERO; P];
    for (l, out) in lags.iter_mut().enumerate() {
        let lag = l + 1;
        let mut acc = E::ZERO;
        for n in lag..x.len() {
            acc = acc + x[n] * x[n - lag];
        }
        *out = acc;
    }
    levinson_split(r0[0], &lags)
}

/// `x > 0`, false for NaN: the recursion stops on a non-positive or NaN error.
#[inline(always)]
#[thermite::no_panic]
fn positive<E: FloatElement>(x: E) -> bool {
    x.partial_cmp(&E::ZERO) == Some(core::cmp::Ordering::Greater)
}

/// Linear prediction of `x` by Burg's method (J. P. Burg, "Maximum entropy spectral
/// analysis", PhD thesis, Stanford University, 1975): each order's reflection coefficient
/// minimizes the summed forward and backward prediction error energy over the data,
/// `$k_m = -2 \sum f_n b_{n-1} / \sum (f_n^2 + b_{n-1}^2)$`, so `$|k_m| \le 1$` always and the
/// predictor is minimum phase, with no windowing of the data (as MATLAB's `arburg`). The
/// `error` is the final mean of the forward and backward error energies per sample.
///
/// # Panics
///
/// If `x` has `P` samples or fewer.
#[cfg(feature = "alloc")]
pub fn burg<E: FloatElement, const P: usize>(x: &[E]) -> Lpc<E, P> {
    let n = x.len();
    assert!(n > P, "burg needs more than P samples");
    let mut out = Lpc {
        a: [E::ZERO; P],
        reflection: [E::ZERO; P],
        error: E::ZERO,
    };
    let mut f = alloc::vec::Vec::from(x);
    let mut b = alloc::vec::Vec::from(x);
    let mut err = x.iter().fold(E::ZERO, |s, &v| s + v * v) / E::from_int(n as thermite::LargeInt);
    for m in 0..P {
        // Forward errors f[m+1..n], backward errors b[m..n-1] (one sample behind).
        let (mut num, mut den) = (E::ZERO, E::ZERO);
        for t in m + 1..n {
            num = num + f[t] * b[t - 1];
            den = den + f[t] * f[t] + b[t - 1] * b[t - 1];
        }
        let k = if positive(den) { -(num + num) / den } else { E::ZERO };
        for t in (m + 1..n).rev() {
            let (ft, bt) = (f[t], b[t - 1]);
            f[t] = ft + k * bt;
            b[t] = bt + k * ft;
        }
        let prev = out.a;
        for q in 0..m {
            out.a[q] = prev[q] + k * prev[m - 1 - q];
        }
        out.a[m] = k;
        out.reflection[m] = k;
        err = err * (E::ONE - k * k);
    }
    out.error = err;
    out
}

/// Linear prediction of `x` by the covariance method: the predictor minimizing the
/// prediction error over `$n = P .. N-1$` only (no samples assumed outside the data),
/// solving `$\Phi a = -\psi$` with `$\Phi_{ij} = \sum_n x_{n-i} x_{n-j}$` by a Cholesky
/// factorization (MATLAB's `arcov`). It recovers an exact autoregression exactly, but the
/// predictor need not be minimum phase. `reflection` is left zero, and `error` is the
/// residual energy. `None` if `$\Phi$` is singular (the data satisfy a shorter
/// recursion).
///
/// # Panics
///
/// If `x` has `P` samples or fewer.
#[cfg(feature = "alloc")]
pub fn covariance<E: FloatElement + thermite::math::ScalarMath, const P: usize>(x: &[E]) -> Option<Lpc<E, P>> {
    let n = x.len();
    assert!(n > P, "covariance needs more than P samples");
    let mut phi = [[E::ZERO; P]; P];
    let mut psi = [E::ZERO; P];
    let mut e0 = E::ZERO;
    for t in P..n {
        e0 = e0 + x[t] * x[t];
        for i in 0..P {
            psi[i] = psi[i] + x[t] * x[t - 1 - i];
            for j in 0..=i {
                phi[i][j] = phi[i][j] + x[t - 1 - i] * x[t - 1 - j];
            }
        }
    }
    // Cholesky, lower triangle in place.
    for j in 0..P {
        let mut d = phi[j][j];
        for k in 0..j {
            d = d - phi[j][k] * phi[j][k];
        }
        if !positive(d) {
            return None;
        }
        let d = d.scalar_sqrt();
        phi[j][j] = d;
        for i in j + 1..P {
            let mut s = phi[i][j];
            for k in 0..j {
                s = s - phi[i][k] * phi[j][k];
            }
            phi[i][j] = s / d;
        }
    }
    // L y = -psi, the residual energy is e0 - |y|^2, then L^T a = y.
    let mut y = [E::ZERO; P];
    let mut err = e0;
    for i in 0..P {
        let mut s = -psi[i];
        for k in 0..i {
            s = s - phi[i][k] * y[k];
        }
        y[i] = s / phi[i][i];
        err = err - y[i] * y[i];
    }
    let mut a = [E::ZERO; P];
    for i in (0..P).rev() {
        let mut s = y[i];
        for k in i + 1..P {
            s = s - phi[k][i] * a[k];
        }
        a[i] = s / phi[i][i];
    }
    Some(Lpc {
        a,
        reflection: [E::ZERO; P],
        error: if positive(err) { err } else { E::ZERO },
    })
}
