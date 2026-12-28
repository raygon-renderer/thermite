//! Building coefficients that make a spline pass through given data points.
//!
//! Every function here is bank-shaped: `ys` holds `n` rows of `stride`
//! values, row `j` being sample `j` of every spline (`ys[j * stride + s]`), and
//! the output uses the matching [`SplineBank`](crate::SplineBank) layout. Lanes
//! run across splines, so each step is a row of vector loads, FMAs and stores
//! with no gathers. For a single spline, pass `stride = 1` and a 1-lane `V`
//! (`Vector<f64>`). A lanes-along-the-data path for one long spline is future
//! work.
//!
//! `stride` must be a multiple of `V::LANES`. Padding lanes are computed like
//! any other and hold unspecified values.

use thermite::prelude::*;

use crate::SplineVector;
use thermite_curves::for_each_coord;
use thermite_curves::util::{index_splat, load_window, store_lanes};

/// Rows of the [`CatmullRom`](crate::CatmullRom) coefficients for `n` samples:
/// the samples themselves plus one linearly extrapolated row at each end.
pub const fn catmull_rom_rows(n: usize) -> usize {
    n + 2
}

/// Rows of the [`CubicHermite`](crate::CubicHermite) coefficients from [`pchip`].
pub const fn pchip_rows(n: usize) -> usize {
    4 * (n - 1)
}

/// Rows of the [`CubicBSpline`](crate::CubicBSpline) coefficients from
/// [`bspline_natural`].
pub const fn bspline_rows(n: usize) -> usize {
    n + 2
}

/// Rows of the closed-curve coefficients from [`closed_coeffs`] for `n` samples.
pub const fn closed_rows(n: usize) -> usize {
    n + 3
}

#[inline(always)]
fn check<V: GenericVector>(ys: usize, stride: usize, out: usize, out_rows: usize) -> usize {
    assert!(
        stride > 0 && stride % V::LANES == 0,
        "stride must be a positive multiple of V::LANES"
    );
    assert_eq!(ys % stride, 0, "ys must be whole rows");
    let n = ys / stride;
    assert!(n >= 2, "at least two samples");
    assert_eq!(Some(out), out_rows.checked_mul(stride), "out has the wrong length");
    n
}

/// Catmull-Rom coefficients that interpolate `n >= 2` evenly spaced samples
/// per spline, for a [`Uniform`](crate::Uniform) knot set of `n - 1` segments.
/// The two end rows extend the first and last segment linearly
/// (`2 y_0 - y_1`, `2 y_{n-1} - y_{n-2}`).
///
/// # Panics
///
/// If `stride` is not a positive multiple of `V::LANES`, `ys` is not whole
/// rows, there are fewer than two rows, or `out` is not
/// [`catmull_rom_rows(n)`](catmull_rom_rows) rows.
#[inline(always)]
pub fn catmull_rom<V: SplineVector>(ys: &[V::Element], stride: usize, out: &mut [V::Element]) {
    let n = ys.len() / stride.max(1);
    check::<V>(ys.len(), stride, out.len(), catmull_rom_rows(n));
    catmull_rom_rows_impl::<V>(ys, stride, out);
}

/// Coefficients of a closed uniform curve through `n >= 3` samples per spline:
/// the rows `[P_{n-1}, P_0, .., P_{n-1}, P_0, P_1]`. With
/// [`Periodic::new(Uniform::new(x0, h, n))`](crate::Periodic) knots (`n`
/// segments) this is a closed [`CatmullRom`](crate::CatmullRom) curve through
/// every sample, or a closed (approximating) [`CubicBSpline`](crate::CubicBSpline)
/// curve with the samples as control points.
///
/// # Panics
///
/// If `stride` is not a positive multiple of `V::LANES`, `ys` is not whole
/// rows, there are fewer than three rows, or `out` is not
/// [`closed_rows(n)`](closed_rows) rows.
#[inline(always)]
pub fn closed_coeffs<V: SplineVector>(ys: &[V::Element], stride: usize, out: &mut [V::Element]) {
    let n = ys.len() / stride.max(1);
    check::<V>(ys.len(), stride, out.len(), closed_rows(n));
    assert!(n >= 3, "at least three samples");
    closed_coeffs_impl::<V>(ys, stride, out);
}

#[thermite::dispatch(V, outline)]
#[thermite::no_panic]
fn closed_coeffs_impl<V: SplineVector>(ys: &[V::Element], stride: usize, out: &mut [V::Element]) {
    let n = ys.len() / stride;
    let mut c = 0;
    while c < stride {
        // SAFETY (all accesses): source rows below n, destination rows below
        // n + 3, c + LANES <= stride.
        unsafe {
            st(ld::<V>(ys, stride, n - 1, c), out, stride, 0, c);
            let mut j = 0;
            while j < n {
                st(ld::<V>(ys, stride, j, c), out, stride, j + 1, c);
                j += 1;
            }
            st(ld::<V>(ys, stride, 0, c), out, stride, n + 1, c);
            st(ld::<V>(ys, stride, 1, c), out, stride, n + 2, c);
        }
        c += V::LANES;
    }
}

/// Monotone piecewise-cubic interpolation (Fritsch-Carlson slopes with the
/// weighted harmonic mean, matching scipy's `PchipInterpolator`): no
/// overshoot between samples, and a monotone run of data stays monotone.
/// Knots `x` are shared by every spline and may be uneven. The result is
/// [`CubicHermite`](crate::CubicHermite) coefficients for
/// [`NonUniform::new(x)`](crate::NonUniform::new).
///
/// End slopes use the one-sided three-point estimate with the same shape
/// guards as scipy (Moler, _Numerical Computing with MATLAB_, 3.6). Two samples give a
/// straight line.
///
/// # Panics
///
/// As [`catmull_rom`], plus `x.len() != n` or `x` not strictly increasing.
#[inline(always)]
pub fn pchip<V: SplineVector>(x: &[V::Element], ys: &[V::Element], stride: usize, out: &mut [V::Element]) {
    let n = ys.len() / stride.max(1);
    check::<V>(ys.len(), stride, out.len(), pchip_rows(n.max(2)));
    assert_eq!(x.len(), n, "one knot per sample");
    assert!(x.windows(2).all(|w| w[0] < w[1]), "knots must be strictly increasing");
    pchip_impl::<V>(x, ys, stride, out);
}

/// Cubic B-spline coefficients that interpolate `n >= 2` evenly spaced samples
/// per spline, with natural ends (zero second derivative at both ends), for a
/// [`Uniform`](crate::Uniform) knot set of `n - 1` segments.
///
/// Solves `c_j + 4 c_{j+1} + c_{j+2} = 6 y_j` for the interior rows by the
/// Thomas algorithm. The matrix is the same for every spline, so its
/// factorization is computed once and every step is a row of vector ops.
///
/// # Panics
///
/// As [`catmull_rom`], with `out` [`bspline_rows(n)`](bspline_rows) rows.
#[inline(always)]
pub fn bspline_natural<V: SplineVector>(ys: &[V::Element], stride: usize, out: &mut [V::Element]) {
    let n = ys.len() / stride.max(1);
    check::<V>(ys.len(), stride, out.len(), bspline_rows(n));
    bspline_natural_impl::<V>(ys, stride, out);
}

/// Row `r`, columns `c .. c + LANES`.
///
/// # Safety
///
/// `(r + 1) * stride <= rows.len()` and `c + LANES <= stride`.
#[inline(always)]
#[thermite::no_panic]
unsafe fn ld<V: GenericVector>(rows: &[V::Element], stride: usize, r: usize, c: usize) -> V {
    unsafe { V::load_unaligned(rows.as_ptr().add(r * stride + c)) }
}

/// # Safety
///
/// As [`ld`].
#[inline(always)]
#[thermite::no_panic]
unsafe fn st<V: GenericVector>(v: V, rows: &mut [V::Element], stride: usize, r: usize, c: usize) {
    unsafe { v.store_unaligned(rows.as_mut_ptr().add(r * stride + c)) }
}

#[thermite::dispatch(V, outline)]
#[thermite::no_panic]
fn catmull_rom_rows_impl<V: SplineVector>(ys: &[V::Element], stride: usize, out: &mut [V::Element]) {
    let n = ys.len() / stride;
    let mut c = 0;
    while c < stride {
        // SAFETY (all accesses): rows below n in `ys`, below n + 2 in `out`,
        // and c + LANES <= stride.
        unsafe {
            let mut j = 0;
            while j < n {
                st(ld::<V>(ys, stride, j, c), out, stride, j + 1, c);
                j += 1;
            }
            let (y0, y1) = (ld::<V>(ys, stride, 0, c), ld::<V>(ys, stride, 1, c));
            let (ya, yb) = (ld::<V>(ys, stride, n - 1, c), ld::<V>(ys, stride, n - 2, c));
            st(y0.mul_adde(V::TWO, -y1), out, stride, 0, c);
            st(ya.mul_adde(V::TWO, -yb), out, stride, n + 1, c);
        }
        c += V::LANES;
    }
}

/// `true` where `a` and `b` are both positive or both negative.
#[inline(always)]
#[thermite::no_panic]
fn same_strict_sign<V: SplineVector>(a: V, b: V) -> V::Mask {
    (a.cmp_gt(V::ZERO) & b.cmp_gt(V::ZERO)) | (a.cmp_lt(V::ZERO) & b.cmp_lt(V::ZERO))
}

/// The one-sided slope at an end, from the end
/// segment's width and slope (`h0`, `m0`) and its neighbour's (`h1`, `m1`).
#[inline(always)]
#[thermite::no_panic]
fn pchip_edge<V: SplineVector>(h0: V, h1: V, m0: V, m1: V) -> V {
    let d = (h0 + h0 + h1).mul_adde(m0, -(h0 * m1)) / (h0 + h1);
    // Sign as in numpy: -1, 0 or 1. Zero only matches zero.
    let both_zero = d.cmp_eq(V::ZERO) & m0.cmp_eq(V::ZERO);
    let keep = same_strict_sign(d, m0) | both_zero;
    let m_sign_differs = !(same_strict_sign(m0, m1) | (m0.cmp_eq(V::ZERO) & m1.cmp_eq(V::ZERO)));
    let three_m0 = m0 * thermite::const_splat!(int <V::Element>: 3);
    let clamp = m_sign_differs & d.abs().cmp_gt(three_m0.abs());
    keep.select(clamp.select(three_m0, d), V::ZERO)
}

/// Interior slope at a sample: weighted harmonic mean of the neighbouring
/// segment slopes, 0 where they differ in sign or either is 0.
#[inline(always)]
#[thermite::no_panic]
fn pchip_interior<V: SplineVector>(h_prev: V, h_next: V, m_prev: V, m_next: V) -> V {
    let w1 = (h_next + h_next) + h_prev;
    let w2 = h_next + (h_prev + h_prev);
    let whmean = (w1 / m_prev + w2 / m_next) / (w1 + w2);
    same_strict_sign(m_prev, m_next).select(V::ONE / whmean, V::ZERO)
}

/// Width and slope of segment `k`, columns `c .. c + LANES`.
///
/// # Safety
///
/// `k + 2 <= x.len()`, sample rows `k + 1` in bounds, `c + LANES <= stride`.
#[inline(always)]
unsafe fn pchip_segment<V: SplineVector>(
    x: &[V::Element],
    ys: &[V::Element],
    stride: usize,
    k: usize,
    c: usize,
) -> (V, V) {
    let h = V::splat(x[k + 1]) - V::splat(x[k]);
    (
        h,
        unsafe { ld::<V>(ys, stride, k + 1, c) - ld::<V>(ys, stride, k, c) } / h,
    )
}

#[thermite::dispatch(V, outline)]
fn pchip_impl<V: SplineVector>(x: &[V::Element], ys: &[V::Element], stride: usize, out: &mut [V::Element]) {
    let n = ys.len() / stride;
    let mut c = 0;
    while c < stride {
        // SAFETY (all accesses): sample rows below n, output rows below
        // 4 (n - 1), and c + LANES <= stride.
        unsafe {
            let (h0, m0) = pchip_segment::<V>(x, ys, stride, 0, c);
            if n == 2 {
                // Two samples: the straight line.
                st(ld::<V>(ys, stride, 0, c), out, stride, 0, c);
                st(h0 * m0, out, stride, 1, c);
                st(ld::<V>(ys, stride, 1, c), out, stride, 2, c);
                st(h0 * m0, out, stride, 3, c);
                c += V::LANES;
                continue;
            }
            let (h1, m1) = pchip_segment::<V>(x, ys, stride, 1, c);
            let mut d = pchip_edge(h0, h1, m0, m1);
            // Segments k - 1, k and k + 1 (width, slope), and `d` is the slope at sample k.
            let (mut h_before, mut m_before) = (h0, m0);
            let (mut h, mut m, mut h_next, mut m_next) = (h0, m0, h1, m1);
            let mut k = 0;
            while k + 1 < n {
                // Slope at sample k + 1: interior mean, or the end estimate from
                // the last segment and the one before it.
                let d_next = if k + 2 == n {
                    pchip_edge(h, h_before, m, m_before)
                } else {
                    pchip_interior(h, h_next, m, m_next)
                };
                let r = 4 * k;
                st(ld::<V>(ys, stride, k, c), out, stride, r, c);
                st(h * d, out, stride, r + 1, c);
                st(ld::<V>(ys, stride, k + 1, c), out, stride, r + 2, c);
                st(h * d_next, out, stride, r + 3, c);
                d = d_next;
                k += 1;
                if k + 1 < n {
                    (h_before, m_before) = (h, m);
                    (h, m) = (h_next, m_next);
                    if k + 2 < n {
                        (h_next, m_next) = pchip_segment::<V>(x, ys, stride, k + 1, c);
                    }
                }
            }
        }
        c += V::LANES;
    }
}

/// The Thomas algorithm's `c'_i` for the `(1, 4, 1)` matrix: `$c'_0 = \tfrac14$`,
/// `$c'_i = \frac{1}{4 - c'_{i-1}}$`. The sequence reaches its fixed point
/// `$2 - \sqrt{3}$` within a few dozen steps in either precision and then stays
/// there, so a short table plus that last value covers every `i` exactly.
struct ThomasFactors<E> {
    table: [E; 64],
    len: usize,
}

#[thermite::no_panic_all]
impl<E: FloatElement> ThomasFactors<E> {
    fn new() -> Self {
        let four = E::from_int(4);
        let mut table = [E::ZERO; 64];
        let mut prev = E::ZERO;
        let mut len = 0;
        while len < 64 {
            let next = E::ONE / (four - prev);
            table[len] = next;
            len += 1;
            if next == prev {
                break;
            }
            prev = next;
        }
        Self { table, len }
    }

    #[inline(always)]
    #[may_panic]
    fn get(&self, i: usize) -> E {
        self.table[if i < self.len { i } else { self.len - 1 }]
    }
}

#[thermite::dispatch(V, outline)]
fn bspline_natural_impl<V: SplineVector>(ys: &[V::Element], stride: usize, out: &mut [V::Element]) {
    let n = ys.len() / stride;
    // Natural ends give c_1 = y_0 and c_n = y_{n-1}. The unknowns are
    // c_2 .. c_{n-1}, m = n - 2 of them, with equation i (0-based) for sample
    // i + 1: c_{i+1} + 4 c_{i+2} + c_{i+3} = 6 y_{i+1}.
    let m = n - 2;
    let cp = ThomasFactors::<V::Element>::new();
    let six: V = thermite::const_splat!(int <V::Element>: 6);
    let mut c = 0;
    while c < stride {
        // SAFETY (all accesses): sample rows below n, output rows below n + 2,
        // and c + LANES <= stride.
        unsafe {
            let first = ld::<V>(ys, stride, 0, c);
            let last = ld::<V>(ys, stride, n - 1, c);
            st(first, out, stride, 1, c);
            st(last, out, stride, n, c);
            // Forward sweep: d'_i = (d_i - d'_{i-1}) c'_i, stored in out row i + 2.
            let mut dp = V::ZERO;
            let mut i = 0;
            while i < m {
                let mut d = six * ld::<V>(ys, stride, i + 1, c);
                if i == 0 {
                    d = d - first;
                }
                if i + 1 == m {
                    d = d - last;
                }
                dp = (d - dp) * V::splat(cp.get(i));
                st(dp, out, stride, i + 2, c);
                i += 1;
            }
            // Back substitution: x_i = d'_i - c'_i x_{i+1}.
            let mut next = V::ZERO;
            let mut i = m;
            while i > 0 {
                i -= 1;
                // `next` is 0 for the last unknown, so x_{m-1} = d'_{m-1}.
                let x = V::splat(cp.get(i)).mul_adde(-next, ld::<V>(out, stride, i + 2, c));
                st(x, out, stride, i + 2, c);
                next = x;
            }
            // Natural end rows: c_0 = 2 c_1 - c_2, c_{n+1} = 2 c_n - c_{n-1}.
            let c2 = ld::<V>(out, stride, 2, c);
            let cn1 = ld::<V>(out, stride, n - 1, c);
            st(first.mul_adde(V::TWO, -c2), out, stride, 0, c);
            st(last.mul_adde(V::TWO, -cn1), out, stride, n + 1, c);
        }
        c += V::LANES;
    }
}

/// Knot spacing for [`catmull_rom_curve`], from the distance `d` between
/// consecutive points: `$d^\alpha$`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Parametrization {
    /// `$\alpha = 0$`: equal spacing, the classic Catmull-Rom. Can overshoot,
    /// loop or cusp when points are unevenly spaced.
    Uniform,
    /// `$\alpha = \tfrac12$`: never forms cusps or self-intersections within a segment
    /// (Yuksel, Schaefer, Keyser, _Parameterization and applications of
    /// Catmull-Rom curves_, CAD 2011). The usual choice for camera paths.
    Centripetal,
    /// `$\alpha = 1$`: knot spacing equals chord length.
    Chordal,
}

/// A Catmull-Rom curve through `n >= 2` points in `D` dimensions, given as one
/// slice per coordinate. Writes the `n` knots (`knots[0] = 0`, spaced by
/// `param`) and, per coordinate, `4 (n - 1)` [`CubicHermite`](crate::CubicHermite)
/// coefficients. Build the curve with
/// `SplineCurve::<_, _, CubicHermite, D>::new(NonUniform::new(knots), coeffs)`.
///
/// Interior tangents are those of the Barry-Goldman pyramid, the non-uniform
/// Catmull-Rom, so the result equals that curve exactly (to rounding):
/// `m_j = (P_j - P_{j-1}) / (t_j - t_{j-1}) - (P_{j+1} - P_{j-1}) / (t_{j+1} - t_{j-1}) + (P_{j+1} - P_j) / (t_{j+1} - t_j)`.
/// The end tangents are the end chords, which is what reflecting a phantom
/// point through each end gives.
///
/// Lanes run along the points: knots come from a vector prefix sum, and the
/// tangent reciprocals are shared by every coordinate.
///
/// # Panics
///
/// If the point slices differ in length or hold fewer than two points, the
/// output lengths are wrong, or (for non-uniform spacing) two consecutive
/// points coincide.
#[inline(always)]
pub fn catmull_rom_curve<V: SplineVector, const D: usize>(
    points: [&[V::Element]; D],
    param: Parametrization,
    knots: &mut [V::Element],
    coeffs: [&mut [V::Element]; D],
) {
    assert!(D > 0, "at least one coordinate");
    let n = points[0].len();
    assert!(n >= 2, "at least two points");
    assert!(n <= i32::MAX as usize / 4, "too many points");
    assert!(points.iter().all(|p| p.len() == n), "every coordinate needs n points");
    assert_eq!(knots.len(), n, "one knot per point");
    assert!(
        coeffs.iter().all(|c| c.len() == 4 * (n - 1)),
        "each coordinate needs 4 (n - 1) coefficients"
    );
    curve_knots::<V, D, false>(points, param, knots);
    assert!(knots.windows(2).all(|w| w[0] < w[1]), "consecutive points coincide");
    curve_tangents::<V, D, false>(points, knots, coeffs);
}

/// A closed Catmull-Rom curve through `n >= 3` points: [`catmull_rom_curve`]
/// plus a closing segment from the last point back to the first. Writes
/// `n + 1` knots (`knots[n]` is the total parameter length including the
/// closing chord) and, per coordinate, `4 n` [`CubicHermite`](crate::CubicHermite)
/// coefficients. Build the curve with
/// `SplineCurve::<_, _, CubicHermite, D>::new(Periodic::new(NonUniform::new(knots)), coeffs)`.
///
/// Every tangent, the seam included, is the Barry-Goldman tangent with
/// wrapped neighbours (`P_{-1} = P_{n-1}`, `P_n = P_0`, `P_{n+1} = P_1`) and
/// wrapped knots (`t_{-1} = t_{n-1} - L`, `t_{n+1} = L + t_1`, `L = knots[n]`),
/// so the curve is C1 everywhere and has no special end handling.
///
/// # Panics
///
/// If the point slices differ in length or hold fewer than three points, the
/// output lengths are wrong, or consecutive points (including last and first)
/// coincide.
#[inline(always)]
pub fn catmull_rom_curve_closed<V: SplineVector, const D: usize>(
    points: [&[V::Element]; D],
    param: Parametrization,
    knots: &mut [V::Element],
    coeffs: [&mut [V::Element]; D],
) {
    assert!(D > 0, "at least one coordinate");
    let n = points[0].len();
    assert!(n >= 3, "at least three points");
    assert!(n <= i32::MAX as usize / 4, "too many points");
    assert!(points.iter().all(|p| p.len() == n), "every coordinate needs n points");
    assert_eq!(knots.len(), n + 1, "n + 1 knots");
    assert!(
        coeffs.iter().all(|c| c.len() == 4 * n),
        "each coordinate needs 4 n coefficients"
    );
    curve_knots::<V, D, true>(points, param, knots);
    assert!(knots.windows(2).all(|w| w[0] < w[1]), "consecutive points coincide");
    curve_tangents::<V, D, true>(points, knots, coeffs);
}

#[thermite::dispatch(V, outline)]
fn curve_knots<V: SplineVector, const D: usize, const CLOSED: bool>(
    points: [&[V::Element]; D],
    param: Parametrization,
    knots: &mut [V::Element],
) {
    let n = points[0].len();
    let segments = if const { CLOSED } { n } else { n - 1 };
    knots[0] = V::Element::ZERO;
    let mut carry = V::ZERO;
    let mut b = 0;
    while b < segments {
        let count = (segments - b).min(V::LANES);
        let last: V::Mask = (V::Unsigned::indexed() + index_splat::<V>(b))
            .cmp_eq(index_splat::<V>(n - 1))
            .cast();
        let mut d2 = V::ZERO;
        for p in &points {
            let mut next = load_window::<V>(p, b as isize + 1);
            if const { CLOSED } {
                next = last.select(V::splat(p[0]), next);
            }
            let d = next - load_window::<V>(p, b as isize);
            d2 = d.mul_adde(d, d2);
        }
        let h = match param {
            Parametrization::Uniform => V::ONE,
            Parametrization::Centripetal => d2.sqrt().sqrt(),
            Parametrization::Chordal => d2.sqrt(),
        };
        // Lanes past the last segment add nothing, so the scan's top lane is
        // the running total.
        let h = V::prefix_mask(count).select(h, V::ZERO);
        let k = h.prefix_sum() + carry;
        store_lanes(k, knots, b + 1, count);
        carry = k.reverse().broadcast::<0>();
        b += V::LANES;
    }
}

#[thermite::dispatch(V, outline)]
fn curve_tangents<V: SplineVector, const D: usize, const CLOSED: bool>(
    points: [&[V::Element]; D],
    knots: &[V::Element],
    coeffs: [&mut [V::Element]; D],
) {
    let n = points[0].len();
    let segments = if const { CLOSED } { n } else { n - 1 };
    let last_segment = index_splat::<V>(segments - 1);
    let penultimate = index_splat::<V>(n - 2);
    let mut b = 0;
    while b < segments {
        let count = (segments - b).min(V::LANES);
        let bi = b as isize;
        let (k0, k1, k2, mut k3) = (
            load_window::<V>(knots, bi - 1),
            load_window::<V>(knots, bi),
            load_window::<V>(knots, bi + 1),
            load_window::<V>(knots, bi + 2),
        );
        let mut k0 = k0;
        let j = V::Unsigned::indexed() + index_splat::<V>(b);
        let first: V::Mask = j.cmp_eq(V::Unsigned::ZERO).cast();
        let last: V::Mask = j.cmp_eq(last_segment).cast();
        if const { CLOSED } {
            let total = knots[n];
            k0 = first.select(V::splat(knots[n - 1] - total), k0);
            k3 = last.select(V::splat(total + knots[1]), k3);
        }
        let h12 = k2 - k1;
        // Shared by every coordinate. Lanes whose neighbours fall outside the
        // curve get nonsense here and are replaced below or never stored.
        let (i01, i02, i12, i13, i23) = (
            V::ONE / (k1 - k0),
            V::ONE / (k2 - k0),
            V::ONE / h12,
            V::ONE / (k3 - k1),
            V::ONE / (k3 - k2),
        );
        let pen: V::Mask = j.cmp_eq(penultimate).cast();
        for_each_coord!(D, d => {
            let (p, out) = (points[d], &mut *coeffs[d]);
            let (mut p0, p1, mut p2, mut p3) = (load_window::<V>(p, bi - 1), load_window::<V>(p, bi), load_window::<V>(p, bi + 1), load_window::<V>(p, bi + 2));
            if const { CLOSED } {
                p0 = first.select(V::splat(p[n - 1]), p0);
                p2 = last.select(V::splat(p[0]), p2);
                p3 = pen.select(V::splat(p[0]), p3);
                p3 = last.select(V::splat(p[1]), p3);
            }
            let chord = (p2 - p1) * i12;
            let mut m1 = (p1 - p0).mul_adde(i01, (p2 - p0).mul_adde(-i02, chord));
            let mut m2 = (p3 - p2).mul_adde(i23, (p3 - p1).mul_adde(-i13, chord));
            if const { !CLOSED } {
                m1 = first.select(chord, m1);
                m2 = last.select(chord, m2);
            }
            let rows = V::interleave_radix_by::<4, 1>([p1, h12 * m1, p2, h12 * m2]);
            let total = 4 * count;
            let mut q = 0;
            while q < 4 {
                let done = q * V::LANES;
                if done < total {
                    store_lanes(rows[q], out, 4 * b + done, total - done);
                }
                q += 1;
            }
        });
        b += V::LANES;
    }
}
