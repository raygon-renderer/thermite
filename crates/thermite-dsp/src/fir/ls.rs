//! Weighted least-squares linear-phase FIR design, as `scipy.signal.firls` (and MATLAB's
//! `firls`), for all four types.
//!
//! The amplitude is a sum of `K` basis functions `$\phi_k(f) = \cos(\pi t_k f)$` (even
//! symmetry) or `$\sin(\pi t_k f)$` (odd symmetry), `f` in units of the Nyquist rate, with
//! `$t_k$` the integers (odd length) or half-integers (even length) the type allows. The
//! coefficients minimize `$\sum_b W_b \int_{\text{band } b} (A(f) - D(f))^2 df$` with `D`
//! linear across each band, so they solve the normal equations `$Q a = b$`. Every
//! entry is an integral in closed form: by the product-to-sum identities,
//! `$Q_{jk} = \tfrac12 [C(t_j - t_k) \pm C(t_j + t_k)]$` with
//! `$C(\tau) = \sum_b W_b \int \cos(\pi \tau f) df$`. Each band integral is taken about the
//! band's midpoint `$f_m$` with half-width `h`, so narrow bands do not cancel:
//!
//! ```math
//! \int_{f_m - h}^{f_m + h} \cos(\pi \tau f) df = 2h \cos(\pi \tau f_m) \operatorname{sinc}(\tau h),
//! \qquad
//! \int_{-h}^{h} u \sin(a u) du = 2 h^2 g(a h), \quad g(x) = \frac{\sin x - x \cos x}{x^2}.
//! ```
//!
//! `Q` is a Gram matrix, so the system is solved by a Cholesky factorization, per lane.
//! It is singular when the bands leave the basis underdetermined (for example many taps
//! and narrow bands with wide gaps between them), and the taps are then NaN.

use alloc::vec;

use thermite::math::TranscendentalMathWithPolicy;
use thermite::prelude::*;

use super::Symmetry;

/// A least-squares design into `taps` (`N` taps per lane): over each band
/// `bands[b] = [f1, f2]` (Hz, `0 <= f1 < f2 <= sample_rate / 2`, bands in order and not
/// overlapping) the amplitude approximates the line from `desired[b][0]` at `f1` to
/// `desired[b][1]` at `f2`, its squared error weighted by `weight[b]` (nonnegative).
/// Unlike scipy, any length and both symmetries are allowed (types II-IV, see the
/// [module docs](super) for the forced zeros of each type).
///
/// # Panics
///
/// If the slices differ in length, `taps` or `bands` is empty, or `N = 1` with odd
/// symmetry.
#[thermite::dispatch(V, outline)]
pub fn firls<V: TranscendentalMathWithPolicy>(
    taps: &mut [V],
    bands: &[[V; 2]],
    desired: &[[V; 2]],
    weight: &[V],
    symmetry: Symmetry,
    sample_rate: V,
) {
    let n = taps.len();
    assert!(n > 0 && !bands.is_empty(), "need taps and bands");
    assert!(desired.len() == bands.len() && weight.len() == bands.len(), "one desired pair and weight per band");
    let odd = symmetry == Symmetry::Odd;
    assert!(!(odd && n == 1), "an odd-symmetric single tap is zero");
    // Twice the basis frequencies t_k: 2k (type I), 2k + 1 (types II, IV), 2k + 2 (type III).
    let (count, first) = match (n % 2 == 1, odd) {
        (true, false) => (n.div_ceil(2), 0),
        (true, true) => (n / 2, 2),
        (false, _) => (n / 2, 1),
    };
    let tt = |k: usize| first + 2 * k;
    let to_nyq = V::TWO / sample_rate;
    let mid_half = |b: usize| {
        let (f1, f2) = (bands[b][0] * to_nyq, bands[b][1] * to_nyq);
        ((f1 + f2) * V::HALF, (f2 - f1) * V::HALF)
    };

    // C(tau) for tau = 0 ..= max t_j + t_k.
    let max_tau = tt(count - 1);
    let mut c = vec![V::ZERO; max_tau + 1];
    for (tau, ct) in c.iter_mut().enumerate() {
        let tau = int::<V>(tau);
        for b in 0..bands.len() {
            let (fm, h) = mid_half(b);
            *ct += weight[b] * (h + h) * (tau * fm).cos_pi() * (tau * h).sinc_pi();
        }
    }
    let sign = if odd { -V::ONE } else { V::ONE };
    let mut q = vec![V::ZERO; count * count];
    for j in 0..count {
        for k in 0..=j {
            let (a, b) = (tt(j), tt(k));
            let v = V::HALF * sign.mul_adde(c[(a + b) / 2], c[(a - b) / 2]);
            q[j * count + k] = v;
            q[k * count + j] = v;
        }
    }
    let mut rhs = vec![V::ZERO; count];
    for (j, r) in rhs.iter_mut().enumerate() {
        let t = int::<V>(tt(j)) * V::HALF;
        for b in 0..bands.len() {
            let (fm, h) = mid_half(b);
            let (d1, d2) = (desired[b][0], desired[b][1]);
            let dm = (d1 + d2) * V::HALF;
            let (s, co) = (t * fm).sincos_pi();
            let flat = (h + h) * (t * h).sinc_pi();
            let slope = (d2 - d1) * h * g(V::PI * t * h);
            let v = if odd { dm * flat * s + slope * co } else { dm * flat * co - slope * s };
            *r += weight[b] * v;
        }
    }
    cholesky_solve(&mut q, &mut rhs, count);

    let half = |a: V| a * V::HALF;
    if n % 2 == 1 {
        let m = n / 2;
        if odd {
            taps[m] = V::ZERO;
            for k in 0..count {
                let v = half(rhs[k]);
                (taps[m - 1 - k], taps[m + 1 + k]) = (v, -v);
            }
        } else {
            taps[m] = rhs[0];
            for k in 1..count {
                let v = half(rhs[k]);
                (taps[m - k], taps[m + k]) = (v, v);
            }
        }
    } else {
        let l = n / 2;
        for k in 0..count {
            let v = half(rhs[k]);
            (taps[l - 1 - k], taps[l + k]) = (v, if odd { -v } else { v });
        }
    }
}

/// `$(\sin x - x \cos x) / x^2$`, by its series below 1 (where the difference cancels).
#[inline(always)]
#[thermite::no_panic]
fn g<V: TranscendentalMathWithPolicy>(x: V) -> V {
    let (s, c) = x.sin_cos();
    let closed = x.nmul_adde(c, s) / (x * x);
    // x / 3 - x^3 / 30 + ..., term ratio -x^2 / (2k (2k + 3)).
    let x2 = x * x;
    let mut term = x / V::splat(<V::Element as FloatElement>::from_int(3));
    let mut sum = term;
    for k in 1..12 {
        term = -(term * x2) / int::<V>(2 * k * (2 * k + 3));
        sum += term;
    }
    x.abs().cmp_lt(V::ONE).select(sum, closed)
}

/// Solves `q x = rhs` in place for symmetric positive definite `q` (`n x n`, row-major,
/// overwritten by its Cholesky factor), per lane.
#[inline(always)]
fn cholesky_solve<V: FloatVector>(q: &mut [V], rhs: &mut [V], n: usize) {
    for j in 0..n {
        let mut d = q[j * n + j];
        for k in 0..j {
            d = q[j * n + k].nmul_adde(q[j * n + k], d);
        }
        let d = d.sqrt();
        q[j * n + j] = d;
        let inv = V::ONE / d;
        for i in j + 1..n {
            let mut s = q[i * n + j];
            for k in 0..j {
                s = q[i * n + k].nmul_adde(q[j * n + k], s);
            }
            q[i * n + j] = s * inv;
        }
    }
    for i in 0..n {
        let mut s = rhs[i];
        for k in 0..i {
            s = q[i * n + k].nmul_adde(rhs[k], s);
        }
        rhs[i] = s / q[i * n + i];
    }
    for i in (0..n).rev() {
        let mut s = rhs[i];
        for k in i + 1..n {
            s = q[k * n + i].nmul_adde(rhs[k], s);
        }
        rhs[i] = s / q[i * n + i];
    }
}

#[inline(always)]
#[thermite::no_panic]
fn int<V: FloatVector>(n: usize) -> V {
    V::splat(<V::Element as FloatElement>::from_int(n as thermite::LargeInt))
}
