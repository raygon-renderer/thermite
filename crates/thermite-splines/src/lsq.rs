//! Least-squares spline fitting: the cubic spline on given breakpoints that
//! best fits weighted data, for a whole bank of data sets at once.
//!
//! Internally the spline is a clamped cubic B-spline on the breakpoints
//! (Cox-de Boor basis, any spacing). The result is written as per-segment
//! [`Monomial`](crate::Monomial) coefficients for
//! [`NonUniform`](crate::NonUniform) knots over the same breakpoints, which
//! evaluate exactly. The banded least-squares system is reduced by Givens
//! rotations row by row (Dierckx, _Curve and Surface
//! Fitting with Splines_, 1993, ch. 4), never forming the normal equations.
//!
//! Bank layout as in [`fit`](crate::fit): `ys[j * stride + s]` is sample `j`
//! of data set `s`, and every data set shares `x`, the weights and the
//! breakpoints. The rotations depend only on those, so they are computed
//! once per sample and applied to every data set with lanes across sets.

use alloc::vec;
use alloc::vec::Vec;

use thermite::prelude::*;

use crate::SplineVector;

/// Why a fit could not be made.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FitError {
    /// `x` is not sorted (non-decreasing).
    Unsorted,
    /// A sample lies outside the breakpoints.
    OutOfRange,
    /// A weight is negative or not finite.
    BadWeight,
    /// Breakpoints are not strictly increasing, or fewer than two.
    BadBreaks,
    /// Some B-spline has no data to pin it down (the Schoenberg-Whitney
    /// condition fails): too few samples, or none in some segments.
    Underdetermined,
}

impl core::fmt::Display for FitError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::Unsorted => "x is not sorted",
            Self::OutOfRange => "a sample lies outside the breakpoints",
            Self::BadWeight => "a weight is negative or not finite",
            Self::BadBreaks => "breakpoints must be at least two and strictly increasing",
            Self::Underdetermined => "too few samples for these breakpoints (Schoenberg-Whitney)",
        })
    }
}

/// The clamped cubic knot vector over `breaks`: each end four times.
pub(crate) fn knot_vector<E: FloatElement>(breaks: &[E]) -> Vec<E> {
    let n = breaks.len() - 1;
    let mut t = Vec::with_capacity(n + 7);
    t.extend_from_slice(&[breaks[0]; 3]);
    t.extend_from_slice(breaks);
    t.extend_from_slice(&[breaks[n]; 3]);
    t
}

/// Segment of `x`: `breaks[l] <= x < breaks[l + 1]`, the last segment closed.
#[inline]
#[thermite::no_panic]
pub(crate) fn segment_of<E: FloatElement>(breaks: &[E], x: E) -> usize {
    let n = breaks.len() - 1;
    breaks[1..n].partition_point(|&b| b <= x)
}

/// The four nonzero cubic B-splines at `u` in knot span `span`
/// (`t[span] <= u < t[span + 1]`): Piegl and Tiller, _The NURBS Book_,
/// algorithm A2.2.
#[inline]
pub(crate) fn basis<E: FloatElement>(t: &[E], span: usize, u: E) -> [E; 4] {
    let mut n = [E::ZERO; 4];
    let (mut left, mut right) = ([E::ZERO; 4], [E::ZERO; 4]);
    n[0] = E::ONE;
    for j in 1..4 {
        left[j] = u - t[span + 1 - j];
        right[j] = t[span + j] - u;
        let mut saved = E::ZERO;
        for r in 0..j {
            let temp = n[r] / (right[r + 1] + left[j - r]);
            n[r] = saved + right[r + 1] * temp;
            saved = left[j - r] * temp;
        }
        n[j] = saved;
    }
    n
}

/// The four nonzero cubic B-splines at `u` and their first three
/// derivatives, `ders[k][j]` = `k`-th derivative of B-spline `span - 3 + j`:
/// Piegl and Tiller, algorithm A2.3.
pub(crate) fn basis_ders<E: FloatElement>(t: &[E], span: usize, u: E) -> [[E; 4]; 4] {
    const P: usize = 3;
    let mut ndu = [[E::ZERO; 4]; 4];
    let (mut left, mut right) = ([E::ZERO; 4], [E::ZERO; 4]);
    ndu[0][0] = E::ONE;
    for j in 1..=P {
        left[j] = u - t[span + 1 - j];
        right[j] = t[span + j] - u;
        let mut saved = E::ZERO;
        for r in 0..j {
            ndu[j][r] = right[r + 1] + left[j - r];
            let temp = ndu[r][j - 1] / ndu[j][r];
            ndu[r][j] = saved + right[r + 1] * temp;
            saved = left[j - r] * temp;
        }
        ndu[j][j] = saved;
    }
    let mut ders = [[E::ZERO; 4]; 4];
    for j in 0..=P {
        ders[0][j] = ndu[j][P];
    }
    let mut a = [[E::ZERO; 4]; 2];
    for r in 0..=P {
        let (mut s1, mut s2) = (0, 1);
        a[0][0] = E::ONE;
        for k in 1..=P {
            let mut d = E::ZERO;
            let rk = r as isize - k as isize;
            let pk = P - k;
            if r >= k {
                a[s2][0] = a[s1][0] / ndu[pk + 1][rk as usize];
                d = a[s2][0] * ndu[rk as usize][pk];
            }
            let j1 = if rk >= -1 { 1 } else { (-rk) as usize };
            let j2 = if r as isize - 1 <= pk as isize { k - 1 } else { P - r };
            for j in j1..=j2 {
                let idx = (rk + j as isize) as usize;
                a[s2][j] = (a[s1][j] - a[s1][j - 1]) / ndu[pk + 1][idx];
                d = d + a[s2][j] * ndu[idx][pk];
            }
            if r <= pk {
                a[s2][k] = -a[s1][k - 1] / ndu[pk + 1][r];
                d = d + a[s2][k] * ndu[r][pk];
            }
            ders[k][r] = d;
            core::mem::swap(&mut s1, &mut s2);
        }
    }
    let mut f = E::from_int(P as thermite::LargeInt);
    for k in 1..=P {
        for j in 0..=P {
            ders[k][j] = ders[k][j] * f;
        }
        f = f * E::from_int((P - k) as thermite::LargeInt);
    }
    ders
}

/// Rows of the [`Monomial`](crate::Monomial) output for `segments` segments.
pub const fn lsq_rows(segments: usize) -> usize {
    4 * segments
}

/// Band width of the triangular factor: 4 for the data rows, 5 once
/// smoothing rows (third-derivative jumps, 5 wide) are rotated in.
pub(crate) const BAND: usize = 5;

/// The weighted design matrix: per sample, its segment and the four nonzero
/// B-splines times the weight.
pub(crate) struct Design<E> {
    pub(crate) t: Vec<E>,
    pub(crate) seg: Vec<usize>,
    pub(crate) rows: Vec<[E; 4]>,
    pub(crate) w: Vec<E>,
}

/// Checks the inputs shared by every fit.
pub(crate) fn check_data<E: FloatElement>(
    x: &[E],
    weights: Option<&[E]>,
    lanes: usize,
    ys: usize,
    stride: usize,
    sets: usize,
) -> Result<(), FitError> {
    assert!(
        stride > 0 && stride % lanes == 0,
        "stride must be a positive multiple of V::LANES"
    );
    assert!(sets <= stride, "sets must not exceed stride");
    let m = x.len();
    assert_eq!(Some(ys), m.checked_mul(stride), "ys must be x.len() rows");
    if let Some(w) = weights {
        assert_eq!(w.len(), m, "one weight per sample");
        if !w.iter().all(|&w| w >= E::ZERO && (w - w) == E::ZERO) {
            return Err(FitError::BadWeight);
        }
    }
    if !x.windows(2).all(|p| p[0] <= p[1]) {
        return Err(FitError::Unsorted);
    }
    Ok(())
}

/// The design matrix for `breaks`, after checking the Schoenberg-Whitney
/// condition.
pub(crate) fn design<E: FloatElement>(x: &[E], weights: Option<&[E]>, breaks: &[E]) -> Result<Design<E>, FitError> {
    if breaks.len() < 2 || !breaks.windows(2).all(|b| b[0] < b[1]) {
        return Err(FitError::BadBreaks);
    }
    let (m, n) = (x.len(), breaks.len() - 1);
    if m == 0 || !(x[0] >= breaks[0] && x[m - 1] <= breaks[n]) {
        return Err(FitError::OutOfRange);
    }
    let t = knot_vector(breaks);
    let nc = n + 3;
    let mut seg = Vec::with_capacity(m);
    let mut rows = Vec::with_capacity(m);
    let mut wv = Vec::with_capacity(m);
    let mut matched = 0;
    // The last sample matched. A repeat of it is the same row again, no new evidence.
    let mut last = None;
    for (j, &xj) in x.iter().enumerate() {
        let l = segment_of(breaks, xj);
        let w = weights.map_or(E::ONE, |w| w[j]);
        let b = basis(&t, l + 3, xj);
        // Schoenberg-Whitney, greedily: each B-spline in order needs its own
        // sample where it is positive, and samples only move right.
        if matched < l && matched < nc {
            return Err(FitError::Underdetermined);
        }
        let repeat = last.is_some_and(|p| xj <= p);
        if matched < nc && matched <= l + 3 && w > E::ZERO && b[matched - l] > E::ZERO && !repeat {
            matched += 1;
            last = Some(xj);
        }
        seg.push(l);
        rows.push([b[0] * w, b[1] * w, b[2] * w, b[3] * w]);
        wv.push(w);
    }
    if matched < nc {
        return Err(FitError::Underdetermined);
    }
    Ok(Design { t, seg, rows, w: wv })
}

/// The data rows reduced by Givens rotations: `r` is banded upper
/// triangular (row `i` holds columns `i .. i + BAND`), `z` the rotated
/// right-hand sides, `nc * stride`.
#[derive(Clone)]
pub(crate) struct Qr<E> {
    pub(crate) r: Vec<[E; BAND]>,
    pub(crate) z: Vec<E>,
}

#[inline(always)]
pub(crate) fn qr<V: SplineVector>(d: &Design<V::Element>, ys: &[V::Element], stride: usize) -> Qr<V::Element> {
    let nc = d.t.len() - 4;
    let mut q = Qr {
        r: vec![[V::Element::ZERO; BAND]; nc],
        z: vec![V::Element::ZERO; nc * stride],
    };
    qr_impl::<V>(d, ys, stride, &mut q);
    q
}

/// Rotates the row `h` (columns `col .. col + BAND`) with right-hand sides
/// `y` (`stride` entries, overwritten) into the triangle `r` / `z`. After
/// each column is eliminated the row shifts left one
/// column, and the triangle row's last entry can fill in its new last slot,
/// so the row is followed down until it vanishes or the matrix ends.
#[inline(always)]
#[thermite::no_panic]
pub(crate) fn rotate_in<V: SplineVector>(
    r: &mut [[V::Element; BAND]],
    z: &mut [V::Element],
    stride: usize,
    col: usize,
    mut h: [V::Element; BAND],
    y: &mut [V::Element],
) {
    let nc = r.len();
    let zero = V::Element::ZERO;
    let mut j = col;
    while j < nc {
        let piv = h[0];
        if piv != zero {
            let rj = &mut r[j];
            let d2 = rj[0] * rj[0] + piv * piv;
            let (c, s, d) = if d2 >= V::Element::EPSILON * V::Element::EPSILON {
                let d = V::splat(d2).sqrt().extract::<0>();
                (rj[0] / d, piv / d, d)
            } else {
                // The squares may underflow: divide by the larger entry first.
                let (ar, ap) = (if rj[0] < zero { -rj[0] } else { rj[0] }, if piv < zero { -piv } else { piv });
                let big = if ar > ap { ar } else { ap };
                let (a, b) = (rj[0] / big, piv / big);
                let d = V::splat(a * a + b * b).sqrt().extract::<0>();
                (a / d, b / d, d * big)
            };
            rj[0] = d;
            let mut q = 1;
            while q < BAND {
                let (a, b) = (rj[q], h[q]);
                rj[q] = c * a + s * b;
                h[q] = c * b - s * a;
                q += 1;
            }
            let (cv, sv) = (V::splat(c), V::splat(s));
            let mut c0 = 0;
            while c0 < stride {
                // SAFETY: row j < nc of z and y have `stride` entries, and
                // c0 + LANES <= stride.
                unsafe {
                    let zp = z.as_mut_ptr().add(j * stride + c0);
                    let yp = y.as_mut_ptr().add(c0);
                    let (zi, yi) = (V::load_unaligned(zp), V::load_unaligned(yp));
                    zi.mul_adde(cv, sv * yi).store_unaligned(zp);
                    yi.mul_adde(cv, -(sv * zi)).store_unaligned(yp);
                }
                c0 += V::LANES;
            }
        }
        // Shift to the next column. The new last slot starts empty.
        h = [h[1], h[2], h[3], h[4], zero];
        if h == [zero; BAND] {
            break;
        }
        j += 1;
    }
}

#[thermite::dispatch(V, outline)]
fn qr_impl<V: SplineVector>(d: &Design<V::Element>, ys: &[V::Element], stride: usize, q: &mut Qr<V::Element>) {
    let mut y = vec![V::Element::ZERO; stride];
    for (j, (&l, row)) in d.seg.iter().zip(&d.rows).enumerate() {
        let w = d.w[j];
        if w == V::Element::ZERO {
            continue;
        }
        for (yi, &v) in y.iter_mut().zip(&ys[j * stride..(j + 1) * stride]) {
            *yi = v * w;
        }
        let h = [row[0], row[1], row[2], row[3], V::Element::ZERO];
        rotate_in::<V>(&mut q.r, &mut q.z, stride, l, h, &mut y);
    }
}

/// Back substitution: the B-spline coefficients, `nc * stride`.
#[inline(always)]
pub(crate) fn back_substitute<V: SplineVector>(q: &Qr<V::Element>, stride: usize) -> Vec<V::Element> {
    let mut c = q.z.clone();
    back_substitute_impl::<V>(&q.r, &mut c, stride);
    c
}

#[thermite::dispatch(V, outline)]
#[thermite::no_panic]
fn back_substitute_impl<V: SplineVector>(r: &[[V::Element; BAND]], c: &mut [V::Element], stride: usize) {
    let nc = r.len();
    let mut i = nc;
    while i > 0 {
        i -= 1;
        let ri = r[i];
        let inv = V::splat(V::Element::ONE / ri[0]);
        let mut col = 0;
        while col < stride {
            // SAFETY: rows i .. min(i + BAND, nc) exist with `stride` entries.
            unsafe {
                let p = c.as_mut_ptr();
                let mut acc = V::load_unaligned(p.add(i * stride + col));
                let mut k = 1;
                while k < BAND {
                    if i + k < nc {
                        acc = V::splat(-ri[k]).mul_adde(V::load_unaligned(p.add((i + k) * stride + col)), acc);
                    }
                    k += 1;
                }
                (acc * inv).store_unaligned(p.add(i * stride + col));
            }
            col += V::LANES;
        }
    }
}

/// Weighted squared residuals of the fit with B-spline coefficients `c`:
/// per sample, summed over the first `sets` data sets, into `per_sample`
/// (when not empty), and the total.
#[thermite::dispatch(V, outline)]
pub(crate) fn residuals<V: SplineVector>(
    d: &Design<V::Element>,
    ys: &[V::Element],
    c: &[V::Element],
    stride: usize,
    sets: usize,
    per_sample: &mut [V::Element],
) -> V::Element {
    let mut total = V::ZERO;
    for (j, (&l, row)) in d.seg.iter().zip(&d.rows).enumerate() {
        let w = V::splat(d.w[j]);
        let mut acc = V::ZERO;
        let mut col = 0;
        while col < stride {
            // SAFETY: data row j and coefficient rows l .. l + 4 <= nc exist.
            let e = unsafe {
                let cp = c.as_ptr();
                let f = V::splat(row[3]).mul_adde(
                    V::load_unaligned(cp.add((l + 3) * stride + col)),
                    V::splat(row[2]).mul_adde(
                        V::load_unaligned(cp.add((l + 2) * stride + col)),
                        V::splat(row[1]).mul_adde(
                            V::load_unaligned(cp.add((l + 1) * stride + col)),
                            V::splat(row[0]) * V::load_unaligned(cp.add(l * stride + col)),
                        ),
                    ),
                );
                V::load_unaligned(ys.as_ptr().add(j * stride + col)).mul_adde(w, -f)
            };
            let real = V::prefix_mask(sets.saturating_sub(col).min(V::LANES));
            acc = real.select(e.mul_adde(e, acc), acc);
            col += V::LANES;
        }
        if !per_sample.is_empty() {
            per_sample[j] = acc.sum_elements();
        }
        total = total + acc;
    }
    total.sum_elements()
}

/// B-spline coefficients (row `i` = B-spline `i`) to per-segment monomial
/// rows: the Taylor terms `$\frac{h^q f^{(q)}(b_l)}{q!}$` at each segment start.
#[thermite::dispatch(V, outline)]
pub(crate) fn to_monomial_rows<V: SplineVector>(
    t: &[V::Element],
    breaks: &[V::Element],
    c: &[V::Element],
    stride: usize,
    out: &mut [V::Element],
) {
    let n = breaks.len() - 1;
    let two = V::Element::ONE + V::Element::ONE;
    for l in 0..n {
        let h = breaks[l + 1] - breaks[l];
        let d = basis_ders(t, l + 3, breaks[l]);
        let fac = [V::Element::ONE, h, h * h / two, h * h * h / (two + two + two)];
        let mut m = [[V::Element::ZERO; 4]; 4];
        for q in 0..4 {
            for k in 0..4 {
                m[q][k] = d[q][k] * fac[q];
            }
        }
        let mut col = 0;
        while col < stride {
            // SAFETY: coefficient rows l .. l + 4 <= n + 3 and output rows
            // 4l .. 4l + 4 exist with `stride` entries.
            unsafe {
                let cp = c.as_ptr();
                let cv = [
                    V::load_unaligned(cp.add(l * stride + col)),
                    V::load_unaligned(cp.add((l + 1) * stride + col)),
                    V::load_unaligned(cp.add((l + 2) * stride + col)),
                    V::load_unaligned(cp.add((l + 3) * stride + col)),
                ];
                let op = out.as_mut_ptr();
                for (q, mq) in m.iter().enumerate() {
                    let a = V::splat(mq[3]).mul_adde(
                        cv[3],
                        V::splat(mq[2]).mul_adde(cv[2], V::splat(mq[1]).mul_adde(cv[1], V::splat(mq[0]) * cv[0])),
                    );
                    a.store_unaligned(op.add((4 * l + q) * stride + col));
                }
            }
            col += V::LANES;
        }
    }
}

/// The weighted least-squares cubic spline on `breaks` for each data set:
/// minimizes `$\sum_j w_j^2 (y_j - f(x_j))^2$` over cubic splines with
/// breakpoints `breaks` (C2 at interior breakpoints). The result matches scipy's
/// `make_lsq_spline` with `k = 3` and the knots `breaks` with each end
/// repeated four times.
///
/// `x` must be sorted and inside `[breaks[0], breaks[last]]`. Repeated `x`
/// are fine. `weights` (one per sample, default all 1) multiply the
/// residuals, as in FITPACK. Writes [`lsq_rows(n)`](lsq_rows) rows of
/// [`Monomial`](crate::Monomial) coefficients, `n = breaks.len() - 1`, for
/// `Spline::new(NonUniform::new(breaks), ..)`. Returns the weighted residual
/// sum of squares over the first `sets` data sets (padding lanes past `sets`
/// are fitted like the others but not counted).
///
/// # Errors
///
/// See [`FitError`]. Nothing is written on error.
///
/// # Panics
///
/// If `stride` is not a positive multiple of `V::LANES`, `sets > stride`,
/// `ys` is not `x.len()` rows, `weights` has the wrong length, or `out` is
/// not [`lsq_rows(n)`](lsq_rows) rows.
#[inline(always)]
pub fn lsq<V: SplineVector>(
    x: &[V::Element],
    ys: &[V::Element],
    stride: usize,
    sets: usize,
    weights: Option<&[V::Element]>,
    breaks: &[V::Element],
    out: &mut [V::Element],
) -> Result<V::Element, FitError> {
    check_data(x, weights, V::LANES, ys.len(), stride, sets)?;
    let d = design(x, weights, breaks)?;
    let n = breaks.len() - 1;
    assert_eq!(
        Some(out.len()),
        lsq_rows(n).checked_mul(stride),
        "out has the wrong length"
    );
    let q = qr::<V>(&d, ys, stride);
    let c = back_substitute::<V>(&q, stride);
    to_monomial_rows::<V>(&d.t, breaks, &c, stride, out);
    Ok(residuals::<V>(&d, ys, &c, stride, sets, &mut []))
}
