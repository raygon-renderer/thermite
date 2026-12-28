//! Smoothing splines with a residual budget: as few segments as the data
//! needs, up to a cap, and as smooth as the budget allows.
//!
//! The method is Dierckx's (_Curve and Surface Fitting with Splines_, 1993,
//! ch. 5), and scipy's `make_splrep` solves the same problem. Starting from one
//! segment, least-squares fits gain breakpoints where the residuals are
//! largest until the weighted residual sum falls under the budget `s` (or
//! the segment cap is hit). Then the spline is smoothed: a penalty on the
//! jumps of the third derivative at the breakpoints, weighted `1 / p`, is
//! added, and `p` is chosen so the residual sum equals `s` exactly. Large
//! `s` gives a single cubic, `s = 0` the interpolating spline.
//!
//! A bank of data sets shares the breakpoints, chosen from the residuals
//! summed over the sets (scipy's `make_splprep` does the same for the
//! coordinates of a curve).

use alloc::vec;
use alloc::vec::Vec;

use thermite::prelude::*;

use crate::SplineVector;
use crate::lsq::{
    BAND, Design, FitError, Qr, back_substitute, check_data, design, lsq_rows, qr, residuals, rotate_in,
    to_monomial_rows,
};

/// How a [`smooth`] fit ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SmoothStatus {
    /// The residual sum is within 0.1% of the budget (or under it, for a
    /// single cubic, which cannot be smoothed further).
    Converged,
    /// The segment cap was reached, or repeated samples disagree, with the
    /// residual sum still over the budget: this is the least-squares fit at
    /// the last breakpoints, the closest they allow.
    Capped,
    /// The smoothing iteration did not reach the budget within its
    /// iteration limit, and the last iterate is returned.
    NotConverged,
}

/// A [`smooth`] result: [`Monomial`](crate::Monomial) coefficients for
/// `Spline::new(NonUniform::new(&breaks), ..)`, in the bank layout.
#[derive(Debug, Clone)]
pub struct Smoothed<E> {
    pub breaks: Vec<E>,
    /// [`lsq_rows(segments)`](lsq_rows) rows of `stride` entries.
    pub coeffs: Vec<E>,
    /// Weighted residual sum of squares over the real data sets.
    pub residual: E,
    pub status: SmoothStatus,
}

#[thermite::no_panic_all]
impl<E> Smoothed<E> {
    pub fn segments(&self) -> usize {
        self.breaks.len() - 1
    }
}

/// Relative tolerance on `|fp - s|`.
#[thermite::no_panic]
fn tol<E: FloatElement>() -> E {
    E::ONE / E::from_int(1000)
}

/// Iteration limit of the smoothing-parameter search.
const MAXIT: usize = 20;

/// A smoothing cubic spline for each data set, with at most `max_segments`
/// segments and weighted residual sum of squares
/// `$\sum_j w_j^2 (y_j - f(x_j))^2 = s$` (summed over the first `sets` data
/// sets), as smooth as that allows. See the [module docs](self).
///
/// Choose `s` from the noise: with weights `$1 / \sigma_j$`, `s` near the
/// number of samples (times `sets`) is the usual choice. When `s` is
/// out of reach within `max_segments`, the result is the least-squares fit
/// at the cap, flagged [`SmoothStatus::Capped`], never silently.
///
/// # Errors
///
/// See [`FitError`], and also [`FitError::Underdetermined`] for fewer than four
/// distinct `x` with a positive weight.
///
/// # Panics
///
/// If `max_segments` is zero, `s` is negative, or as [`lsq`](crate::lsq::lsq).
#[allow(clippy::too_many_arguments)]
#[thermite::dispatch(V, outline)]
pub fn smooth<V: SplineVector>(
    x: &[V::Element],
    ys: &[V::Element],
    stride: usize,
    sets: usize,
    weights: Option<&[V::Element]>,
    s: V::Element,
    max_segments: usize,
) -> Result<Smoothed<V::Element>, FitError> {
    assert!(max_segments > 0, "at least one segment");
    assert!(s >= V::Element::ZERO, "s must be non-negative");
    check_data(x, weights, V::LANES, ys.len(), stride, sets)?;
    let m = x.len();
    let (xs, used) = distinct_samples(x, weights);
    if xs.len() < 4 {
        return Err(FitError::Underdetermined);
    }
    let acc = s * tol::<V::Element>();
    let (xb, xe) = (x[0], x[m - 1]);
    // Breakpoints for interpolation: not-a-knot, every distinct sample but the
    // second and second to last.
    let max_breaks_interp = xs.len() - 2;
    let max_breaks = max_segments.saturating_add(1);

    // Part 1: breakpoints.
    let mut breaks = vec![xb, xe];
    let mut res = vec![V::Element::ZERO; m];
    let mut merged = vec![V::Element::ZERO; xs.len()];
    let mut fpold = V::Element::ZERO;
    let mut nplus = 1usize;
    let mut capped = false;
    let fp_poly;
    {
        let (fp, _) = fit_lsq::<V>(x, ys, stride, sets, weights, &breaks, &mut res)?;
        fp_poly = fp;
    }
    let mut fp = fp_poly;
    for _ in 0..m {
        let fpms = fp - s;
        if abs(fpms) < acc || fpms < V::Element::ZERO {
            break;
        }
        if breaks.len() == 2 {
            nplus = 1;
        } else {
            let delta = fpold - fp;
            let npl1 = if delta > acc {
                to_count(V::Element::from_int(nplus as thermite::LargeInt) * fpms / delta)
            } else {
                nplus * 2
            };
            nplus = (nplus * 2).min(npl1.max(nplus / 2).max(1));
        }
        fpold = fp;
        let mut done = false;
        for j in 0..nplus {
            if breaks.len() >= max_breaks {
                capped = true;
                done = true;
                break;
            }
            merge_residuals(x, &res, &xs, &mut merged);
            let Some(knot) = new_knot(&xs, &breaks, &merged) else {
                capped = true;
                done = true;
                break;
            };
            let at = breaks.partition_point(|&b| b < knot);
            breaks.insert(at, knot);
            if breaks.len() >= max_breaks_interp {
                // Interpolation, if the cap allows it. No spline passes through
                // repeated samples that disagree.
                if max_breaks_interp <= max_breaks {
                    breaks = interpolation_breaks(&xs, xb, xe);
                    capped = xs.len() < used;
                } else {
                    capped = true;
                }
                done = true;
                break;
            }
            if j + 1 < nplus {
                fit_lsq::<V>(x, ys, stride, sets, weights, &breaks, &mut res)?;
            }
        }
        fp = fit_lsq::<V>(x, ys, stride, sets, weights, &breaks, &mut res)?.0;
        if done {
            break;
        }
    }
    // Part 2: the smoothing parameter.
    let d = design(x, weights, &breaks)?;
    let q = qr::<V>(&d, ys, stride);
    let c_inf = back_substitute::<V>(&q, stride);
    let fp_inf = residuals::<V>(&d, ys, &c_inf, stride, sets, &mut []);
    let finish = |c: &[V::Element], residual, status| {
        let mut coeffs = vec![V::Element::ZERO; lsq_rows(breaks.len() - 1) * stride];
        to_monomial_rows::<V>(&d.t, &breaks, c, stride, &mut coeffs);
        Ok(Smoothed {
            breaks: breaks.clone(),
            coeffs,
            residual,
            status,
        })
    };
    if s == V::Element::ZERO && !capped {
        return finish(&c_inf, fp_inf, SmoothStatus::Converged);
    }
    if fp_inf - s > acc {
        // Over budget even without smoothing: only possible at the cap.
        let status = if capped {
            SmoothStatus::Capped
        } else {
            SmoothStatus::NotConverged
        };
        return finish(&c_inf, fp_inf, status);
    }
    if breaks.len() == 2 || s == V::Element::ZERO {
        return finish(&c_inf, fp_inf, SmoothStatus::Converged);
    }

    let disc = discontinuity(&d.t, breaks.len() - 1);
    let mut f = |p: V::Element| -> (V::Element, Vec<V::Element>) {
        let mut qp = q.clone();
        penalize::<V>(&mut qp, &disc, V::Element::ONE / p, stride);
        let c = back_substitute::<V>(&qp, stride);
        (residuals::<V>(&d, ys, &c, stride, sets, &mut []), c)
    };
    let nc = q.r.len();
    let diag = q.r.iter().fold(V::Element::ZERO, |a, r| a + r[0]);
    let p0 = V::Element::from_int(nc as thermite::LargeInt) / diag;
    let (fp, c, converged) = root_rati(&mut f, s, p0, fp_poly - s, fp_inf - s, acc);
    let status = if converged {
        SmoothStatus::Converged
    } else {
        SmoothStatus::NotConverged
    };
    finish(&c, fp, status)
}

/// Least squares on `breaks`: residual sum and per-sample residuals.
#[inline(always)]
fn fit_lsq<V: SplineVector>(
    x: &[V::Element],
    ys: &[V::Element],
    stride: usize,
    sets: usize,
    weights: Option<&[V::Element]>,
    breaks: &[V::Element],
    res: &mut [V::Element],
) -> Result<(V::Element, Vec<V::Element>), FitError> {
    let d: Design<V::Element> = design(x, weights, breaks)?;
    let q = qr::<V>(&d, ys, stride);
    let c = back_substitute::<V>(&q, stride);
    Ok((residuals::<V>(&d, ys, &c, stride, sets, res), c))
}

/// A float count rounded toward zero, saturating.
#[thermite::no_panic]
fn to_count<E: FloatElement>(v: E) -> usize {
    let mut n = 0usize;
    let mut acc = E::ONE;
    // Small counts only (a round adds a handful of knots).
    while acc <= v && n < 1 << 20 {
        n += 1;
        acc = acc + E::ONE;
    }
    n
}

/// The distinct positions of the samples with a positive weight, which are the ones
/// that can carry a breakpoint, and how many such samples there are.
fn distinct_samples<E: FloatElement>(x: &[E], weights: Option<&[E]>) -> (Vec<E>, usize) {
    let mut xs: Vec<E> = Vec::with_capacity(x.len());
    let mut used = 0;
    for (j, &xj) in x.iter().enumerate() {
        if weights.is_some_and(|w| w[j] == E::ZERO) {
            continue;
        }
        used += 1;
        if xs.last().is_none_or(|&l| xj > l) {
            xs.push(xj);
        }
    }
    (xs, used)
}

/// The residuals `res` of the samples `x` summed per distinct sample `xs`
/// (a zero-weight sample has none).
fn merge_residuals<E: FloatElement>(x: &[E], res: &[E], xs: &[E], out: &mut [E]) {
    out.fill(E::ZERO);
    let mut g = 0;
    for (&xj, &r) in x.iter().zip(res) {
        while g + 1 < xs.len() && xs[g + 1] <= xj {
            g += 1;
        }
        out[g] = out[g] + r;
    }
}

/// Knot placement: sum the residuals per segment
/// (a sample on a breakpoint split half and half), take the largest segment
/// with interior samples, and split it at its middle sample. `x` strictly increases.
fn new_knot<E: FloatElement>(x: &[E], breaks: &[E], res: &[E]) -> Option<E> {
    let m = x.len();
    let n = breaks.len() - 1;
    let two = E::ONE + E::ONE;
    let (mut best, mut best_part) = (None, E::ZERO);
    let mut interval = 1;
    let (mut start, mut part) = (0usize, E::ZERO);
    let mut consider = |part: E, lo: usize, hi: usize| {
        if hi - lo > 1 && (best.is_none() || part > best_part) {
            best = Some((lo, hi));
            best_part = part;
        }
    };
    for i in 0..m {
        part = part + res[i];
        if interval < n && x[i] >= breaks[interval] {
            let carry = res[i] / two;
            consider(part - carry, start, i);
            part = carry;
            start = i;
            interval += 1;
        }
    }
    consider(part, start, m - 1);
    // Breakpoints are samples or ends, so the middle sample is a new one.
    best.map(|(lo, hi)| x[(lo + hi).div_ceil(2)])
}

/// Not-a-knot breakpoints: every sample of the strictly increasing `x` except
/// the second and the second to last, with the ends at `xb` and `xe`.
fn interpolation_breaks<E: FloatElement>(x: &[E], xb: E, xe: E) -> Vec<E> {
    let m = x.len();
    let mut b = Vec::with_capacity(m - 2);
    b.push(xb);
    b.extend_from_slice(&x[2..m - 2]);
    b.push(xe);
    b
}

/// Jumps of the B-splines' third derivatives at the interior breakpoints,
/// one 5-wide row per breakpoint (row `jj` covers B-splines `jj .. jj + 5`),
/// scaled by `$(\mathrm{width} / \mathrm{segments})^3$`.
fn discontinuity<E: FloatElement>(t: &[E], segments: usize) -> Vec<[E; BAND]> {
    let len = t.len();
    let delta = t[len - 4] - t[3];
    let h = delta / E::from_int(segments as thermite::LargeInt);
    let scale = h * h * h;
    let mut rows = Vec::with_capacity(segments.saturating_sub(1));
    for jj in 0..segments.saturating_sub(1) {
        let j = jj + 4;
        let mut row = [E::ZERO; BAND];
        for (ii, v) in row.iter_mut().enumerate() {
            let i = jj + ii;
            let mut prod = E::ONE;
            for s in 0..5 {
                if i + s != j {
                    prod = prod * (t[j] - t[i + s]);
                }
            }
            *v = (t[i + 4] - t[i]) / prod * scale;
        }
        rows.push(row);
    }
    rows
}

/// Rotates the penalty rows, weighted `inv_p`, into the triangle.
#[thermite::dispatch(V, outline)]
fn penalize<V: SplineVector>(q: &mut Qr<V::Element>, disc: &[[V::Element; BAND]], inv_p: V::Element, stride: usize) {
    let mut y = vec![V::Element::ZERO; stride];
    for (jj, row) in disc.iter().enumerate() {
        let mut h = *row;
        for v in h.iter_mut() {
            *v = *v * inv_p;
        }
        y.fill(V::Element::ZERO);
        rotate_in::<V>(&mut q.r, &mut q.z, stride, jj, h, &mut y);
    }
}

/// The root of `r(p) = (u p + v) / (p + w)` through three points. `p3`
/// may be infinite.
#[thermite::no_panic]
fn fprati<E: FloatElement>(p1: E, f1: E, p2: E, f2: E, p3: E, f3: E) -> E {
    let h1 = f1 * (f2 - f3);
    let h2 = f2 * (f3 - f1);
    let h3 = f3 * (f1 - f2);
    if p3 == E::ORDER_MAX {
        return -(p2 * h1 + p1 * h2) / h3;
    }
    -(p1 * p2 * h3 + p2 * p3 * h1 + p1 * p3 * h2) / (p1 * h1 + p2 * h2 + p3 * h3)
}

/// Search for `p` with `fp(p) = s`, keeping the bracket
/// `f(p1) > 0 > f(p3)`. Returns the residual, the
/// coefficients and whether it converged.
fn root_rati<E: FloatElement, F: FnMut(E) -> (E, Vec<E>)>(
    f: &mut F,
    s: E,
    p0: E,
    f0: E,
    finf: E,
    acc: E,
) -> (E, Vec<E>, bool) {
    let con1 = E::ONE / E::from_int(10);
    let con9 = E::from_int(9) / E::from_int(10);
    let con4 = E::from_int(4) / E::from_int(100);
    let (mut p1, mut f1, mut p3, mut f3) = (E::ZERO, f0, E::ORDER_MAX, finf);
    let (mut ich1, mut ich3) = (false, false);
    let mut p = p0;
    let mut last = (E::ZERO, Vec::new());
    for _ in 0..MAXIT {
        let (fp, c) = f(p);
        let (p2, f2) = (p, fp - s);
        last = (fp, c);
        if abs(f2) < acc {
            return (last.0, last.1, true);
        }
        if !ich3 {
            if f2 - f3 <= acc {
                // p too large.
                (p3, f3) = (p2, f2);
                p = p * con4;
                if p <= p1 {
                    p = p1 * con9 + p2 * con1;
                }
                continue;
            }
            if f2 < E::ZERO {
                ich3 = true;
            }
        }
        if !ich1 {
            if f1 - f2 <= acc {
                // p too small.
                (p1, f1) = (p2, f2);
                p = p / con4;
                if p3 != E::ORDER_MAX && p >= p3 {
                    p = p2 * con1 + p3 * con9;
                }
                continue;
            }
            if f2 > E::ZERO {
                ich1 = true;
            }
        }
        // f must decrease in p.
        if f1 <= f2 || f2 <= f3 {
            return (last.0, last.1, false);
        }
        p = fprati(p1, f1, p2, f2, p3, f3);
        if f2 < E::ZERO {
            (p3, f3) = (p2, f2);
        } else {
            (p1, f1) = (p2, f2);
        }
    }
    (last.0, last.1, false)
}

#[thermite::no_panic]
fn abs<E: FloatElement>(v: E) -> E {
    if v < E::ZERO { -v } else { v }
}
