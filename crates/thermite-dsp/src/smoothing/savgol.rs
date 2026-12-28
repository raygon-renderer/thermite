//! Savitzky-Golay smoothing and differentiation (A. Savitzky and M. J. E. Golay, "Smoothing
//! and differentiation of data by simplified least squares procedures", Anal. Chem. 36(8),
//! 1964): each output is the value (or a derivative) at one point of the least-squares
//! polynomial of degree `p` through a window of `2m + 1` samples, a fixed FIR.
//!
//! The weights come from Gram polynomials, orthogonal on the window's points `$-m..m$`
//! (P. A. Gorry, "General least-squares smoothing and differentiation by the convolution
//! (Savitzky-Golay) method", Anal. Chem. 62(6), 1990), not from a Vandermonde least-squares
//! solve, whose conditioning grows exponentially with the window (scipy's `savgol_coeffs`
//! solves one):
//!
//! ```math
//! h^{s}_t(i) = \sum_{k=0}^{p} \frac{(2k+1)\, (2m)^{(k)}}{(2m+k+1)^{(k+1)}}\, P_k(i)\, P_k^{(s)}(t),
//! \qquad a^{(b)} = a (a-1) \cdots (a-b+1),
//! ```
//!
//! with the three-term recurrence (and its derivatives)
//! `$P_k^{(s)}(x) = \frac{2(2k-1)}{k(2m-k+1)} (x P_{k-1}^{(s)} + s P_{k-1}^{(s-1)}) -
//! \frac{(k-1)(2m+k)}{k(2m-k+1)} P_{k-2}^{(s)}$`, `$P_0 = 1$`.

use alloc::vec;
use alloc::vec::Vec;

use thermite::prelude::*;

/// The weights `h[i + m]`, `i = -m..m`, giving the `deriv`-th derivative at window
/// position `t` (an offset from the centre, `-m..=m`) of the degree-`order` least-squares
/// polynomial through `2m + 1` samples spaced `delta` apart: `$y^{(s)}(t) = \sum_i h_i
/// x_{c+i}$` (scipy's `savgol_coeffs(..., use="dot")` with `pos = m + t`).
///
/// # Panics
///
/// If `order >= 2m + 1` or `|t| > m`.
pub fn savgol_coeffs<E: FloatElement>(half: usize, order: usize, deriv: usize, t: isize, delta: E) -> Vec<E> {
    let m = half;
    let len = 2 * m + 1;
    assert!(order < len, "the polynomial order must be below the window length");
    assert!(t.unsigned_abs() <= m, "the evaluation point must lie in the window");
    let int = |v: isize| E::from_int(v as thermite::LargeInt);
    // P_k(i) for every window point, and P_k^(s)(t) for s = 0..=deriv.
    let pk = |x: E, s_max: usize| -> Vec<Vec<E>> {
        // table[s][k]
        let mut table = vec![vec![E::ZERO; order + 1]; s_max + 1];
        table[0][0] = E::ONE;
        for k in 1..=order {
            let (kk, mm) = (int(k as isize), int(m as isize));
            let den = kk * (mm + mm - kk + E::ONE);
            let a = int(2 * (2 * k as isize - 1)) / den;
            let b = int((k as isize - 1) * (2 * m as isize + k as isize)) / den;
            for s in 0..=s_max {
                let prev = table[s][k - 1];
                let lower = if s > 0 { int(s as isize) * table[s - 1][k - 1] } else { E::ZERO };
                let back = if k >= 2 { table[s][k - 2] } else { E::ZERO };
                table[s][k] = a * (x * prev + lower) - b * back;
            }
        }
        table
    };
    let at_t = pk(int(t), deriv);
    // Normalizations (2k + 1) (2m)^(k) / (2m + k + 1)^(k + 1), as running products.
    let mut norm = vec![E::ZERO; order + 1];
    for (k, nk) in norm.iter_mut().enumerate() {
        let mut v = int(2 * k as isize + 1) / int((2 * m + k + 1) as isize);
        for j in 0..k {
            // (2m - j) / (2m + k - j)
            v = v * int((2 * m - j) as isize) / int((2 * m + k - j) as isize);
        }
        *nk = v;
    }
    let mut scale = E::ONE;
    for _ in 0..deriv {
        scale = scale / delta;
    }
    (0..len)
        .map(|j| {
            let i = j as isize - m as isize;
            let at_i = pk(int(i), 0);
            let mut h = E::ZERO;
            for k in 0..=order {
                h = h + norm[k] * at_i[0][k] * at_t[deriv][k];
            }
            h * scale
        })
        .collect()
}

/// How [`savgol_filter`] treats the first and last `m` outputs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SavgolEdge<E> {
    /// Evaluate the polynomial fitted to the first (last) whole window at the edge
    /// positions (scipy's default `"interp"`).
    Interp,
    /// Reflect about the end sample (`"mirror"`: `d c b | a b c d`).
    Mirror,
    /// Repeat the end sample (`"nearest"`).
    Nearest,
    /// Pad with a constant (`"constant"`).
    Constant(E),
    /// Periodic (`"wrap"`).
    Wrap,
}

/// Savitzky-Golay filtering of `x` (frames, lanes = channels) into `out`: window `2m + 1`,
/// polynomial `order`, `deriv`-th derivative for samples `delta` apart, edges by `edge`.
/// As `scipy.signal.savgol_filter`.
///
/// # Panics
///
/// As [`savgol_coeffs`], or if `x` is shorter than the window (for [`SavgolEdge::Interp`])
/// or empty, or the lengths differ.
#[inline(always)]
pub fn savgol_filter<V: FloatVector>(
    x: &[V],
    out: &mut [V],
    half: usize,
    order: usize,
    deriv: usize,
    delta: V::Element,
    edge: SavgolEdge<V::Element>,
) {
    savgol_filter_p::<V, crate::policy::DefaultDspPolicy>(x, out, half, order, deriv, delta, edge);
}

/// [`savgol_filter`] under policy `P`. At `Best` and `Reference` precision every output is
/// a compensated dot product of the coefficients with the window (Ogita-Rump-Oishi
/// `Dot2`), so it is within about one rounding of the exact dot of the rounded
/// coefficients. Below that, a plain chain of `mul_adde`.
///
/// # Panics
///
/// As [`savgol_filter`].
// RULE ZERO: scalar coefficient design, then the dispatched `savgol_kernel`.
pub fn savgol_filter_p<V: FloatVector, P: thermite::math::policy::Policy>(
    x: &[V],
    out: &mut [V],
    half: usize,
    order: usize,
    deriv: usize,
    delta: V::Element,
    edge: SavgolEdge<V::Element>,
) {
    let acc = crate::policy::accurate::<P>();
    let n = x.len();
    assert!(n > 0 && out.len() == n, "x and out must have the same nonzero length");
    let m = half;
    let centre = savgol_coeffs::<V::Element>(m, order, deriv, 0, delta);
    if matches!(edge, SavgolEdge::Interp) {
        assert!(n > 2 * m, "interp edges need a whole window");
    }
    savgol_kernel::<V>(x, out, m, order, deriv, delta, edge, &centre, acc);
}

#[thermite::dispatch(V, outline)]
#[allow(clippy::too_many_arguments)]
fn savgol_kernel<V: FloatVector>(
    x: &[V],
    out: &mut [V],
    m: usize,
    order: usize,
    deriv: usize,
    delta: V::Element,
    edge: SavgolEdge<V::Element>,
    centre: &[V::Element],
    acc: bool,
) {
    let n = x.len();
    let len = 2 * m + 1;
    let interp = matches!(edge, SavgolEdge::Interp);
    // Whole windows cover outputs m..n - m, and the rest read through `edge`.
    let lo = m.min(n);
    let hi = if n >= len { n - m } else { lo };
    for c in (0..lo).chain(hi..n) {
        let ci = c as isize;
        out[c] = if interp && c < m {
            let h = savgol_coeffs::<V::Element>(m, order, deriv, ci - m as isize, delta);
            savgol_dot(&h, &x[..len], acc)
        } else if interp {
            let t = ci - (n - 1 - m) as isize;
            let h = savgol_coeffs::<V::Element>(m, order, deriv, t, delta);
            savgol_dot(&h, &x[n - len..], acc)
        } else if acc {
            let (mut s, mut c) = (V::ZERO, V::ZERO);
            for (j, &w) in centre.iter().enumerate() {
                let (p, pe) = crate::policy::two_prod(V::splat(w), savgol_at(x, ci - m as isize + j as isize, edge));
                let (t, se) = crate::policy::two_sum(s, p);
                s = t;
                c += pe + se;
            }
            s + c
        } else {
            let mut acc = V::ZERO;
            for (j, &w) in centre.iter().enumerate() {
                acc = V::splat(w).mul_adde(savgol_at(x, ci - m as isize + j as isize, edge), acc);
            }
            acc
        };
    }
    for (o, w) in out[lo..hi].iter_mut().zip(x.windows(len)) {
        *o = savgol_dot(centre, w, acc);
    }
}

/// `sum_j h[j] w[j]` in one chain, in order, compensated when `comp`.
#[inline(always)]
#[thermite::no_panic]
fn savgol_dot<V: FloatVector>(h: &[V::Element], w: &[V], comp: bool) -> V {
    if comp {
        return crate::policy::dot2_splat(h, w);
    }
    let mut acc = V::ZERO;
    for (&c, &v) in h.iter().zip(w) {
        acc = V::splat(c).mul_adde(v, acc);
    }
    acc
}

/// Sample `i` of `x`, extended past the ends by `edge`.
#[inline(always)]
fn savgol_at<V: FloatVector>(x: &[V], i: isize, edge: SavgolEdge<V::Element>) -> V {
    let n = x.len();
    let ni = n as isize;
    if (0..ni).contains(&i) {
        return x[i as usize];
    }
    match edge {
        SavgolEdge::Interp => V::ZERO,
        SavgolEdge::Mirror => {
            // Period 2 (n - 1) reflection about the end samples.
            if n == 1 {
                return x[0];
            }
            let p = 2 * (ni - 1);
            let r = i.rem_euclid(p);
            x[(if r < ni { r } else { p - r }) as usize]
        }
        SavgolEdge::Nearest => x[if i < 0 { 0 } else { n - 1 }],
        SavgolEdge::Constant(c) => V::splat(c),
        SavgolEdge::Wrap => x[i.rem_euclid(ni) as usize],
    }
}
