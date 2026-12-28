//! Equiripple (minimax) linear-phase FIR design by the Remez exchange: the algorithm of
//! T. W. Parks and J. H. McClellan, "Chebyshev approximation for nonrecursive digital
//! filters with linear phase" (IEEE Trans. Circuit Theory 19(2), 1972), in the general form
//! of McClellan, Parks and Rabiner, "A computer program for designing optimum FIR linear
//! phase digital filters" (IEEE Trans. Audio Electroacoust. 21(6), 1973), which
//! `scipy.signal.remez` and MATLAB's `firpm` also follow, with the numerical safeguards of
//! S.-I. Filip, "A robust and scalable implementation of the Parks-McClellan algorithm for
//! designing FIR filters" (ACM TOMS 43(1), 2016).
//!
//! Every type reduces to a cosine polynomial `$P(f) = \sum_{k<r} \alpha_k \cos 2\pi k f$`
//! (`f` in units of the sample rate): the amplitude is `$A = Q P$` with `Q` = 1, `$\cos \pi
//! f$`, `$\sin 2 \pi f$` or `$\sin \pi f$` for types I to IV, so `P` approximates `$D / Q$`
//! with weight `$W Q$`. In `$x = \cos 2 \pi f$`, `P` is a polynomial of degree `r - 1`, and
//! the best one is the one whose weighted error equioscillates at `r + 1` points
//! (the alternation theorem). Each iteration levels the error on the current reference
//! set (`$\delta$`, in barycentric form), evaluates the error on a dense grid (16 points per
//! coefficient by default, built as scipy does), and moves the reference to the error's
//! alternating extrema. It stops when the reference no longer moves. That is the minimax
//! design on the grid, which scipy and MATLAB return. Its error can peak a few percent
//! above `$\delta$` between grid points. By default the exchange then continues off the
//! grid ([`RemezOptions::refine`]): each peak found on the grid is polished to the error's
//! true local extremum and the reference moves there, until the peaks are level, which
//! gives the minimax design on the bands themselves.
//!
//! Safeguards beyond the 1973 program:
//! - Barycentric weights are formed from sums of logarithms and normalized, so they
//!   neither overflow nor underflow at any length (the 1973 program interleaves the
//!   products, which only postpones it).
//! - Abscissas are held as `$\sin^2 \pi f$` and `$\cos^2 \pi f$`, so the differences the
//!   barycentric formulas divide by keep their precision where the reference crowds
//!   together near `$x = \pm 1$`.
//! - Long designs (more than [`RemezOptions::scaling_above`] coefficients) start from the
//!   reference of the half-length design, rescaled per band (Filip's "reference
//!   scaling"). The equispaced start makes the first levelled deviation so ill
//!   conditioned that double precision returns garbage from a few hundred taps on.
//! - Hitting the iteration limit is reported ([`RemezError::NotConverged`], carrying the
//!   last design), not returned silently as scipy does.
//! - Specifications whose minimax error lies below round-off (wide transition bands, few
//!   and short bands) stop levelling at round-off instead of losing alternation, and
//!   fall back to fewer coefficients (the taps zero-padded) when the requested count
//!   only amplifies rounding into the taps. A design is taken as levelled once its grid
//!   error is within 16 round-off floors (`4 eps max|W D|` each) of the level, so the
//!   result is within about `64 eps max|W D|` of the optimum at the working precision.
//!   Candidates are compared by the error their taps actually realise on a dense
//!   sampling of the bands, and a refined design reports that measured peak as its
//!   `deviation` where it exceeds the levelled one by more than rounding.
//! - The barycentric weights are products of node differences kept in range by exact
//!   power-of-two rescaling (not sums of logarithms, whose rounding grows with the node
//!   count and spoiled the level of long designs).
//!
//! The taps come from `P` sampled at `2r - 1` equispaced frequencies and an inverse
//! cosine transform, then the type's conversion from `$\alpha$` (the 1973 program's).
//! Samples that fall in wide transition bands, where the polynomial is poorly determined
//! by its values on the bands, carry the most rounding.

use alloc::vec;
use alloc::vec::Vec;

use thermite::math::ScalarMath;
use thermite::prelude::*;

use super::Symmetry;

/// Settings of the exchange.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RemezOptions {
    /// Grid points per coefficient (scipy's and MATLAB's default is 16).
    pub grid_density: usize,
    /// Exchange iterations before giving up.
    pub max_iterations: usize,
    /// Designs with more coefficients than this start from the rescaled reference of the
    /// half-length design.
    pub scaling_above: usize,
    /// After the exchange converges on the grid, move the reference to the error's true
    /// peaks between grid points and relevel until they are level: the minimax design on
    /// the bands. Off, the result is the minimax design on the grid, as scipy and MATLAB
    /// return (its error can exceed the reported deviation between grid points by a
    /// few percent).
    pub refine: bool,
}

#[thermite::no_panic_all]
impl Default for RemezOptions {
    fn default() -> Self {
        Self {
            grid_density: 16,
            max_iterations: 100,
            scaling_above: 64,
            refine: true,
        }
    }
}

/// A converged (or last) Remez design.
#[derive(Debug, Clone, PartialEq)]
pub struct Remez<E> {
    /// The taps.
    pub taps: Vec<E>,
    /// `$|\delta|$`: the weighted error's peak. Band `b`'s ripple is `deviation / weight[b]`
    /// (for constant weights).
    pub deviation: E,
    /// The final reference: the frequencies (Hz) where the weighted error peaks with
    /// alternating sign.
    pub extremal: Vec<E>,
    /// Exchange iterations run (summed over the reference-scaling stages).
    pub iterations: usize,
}

/// Why [`remez`] gave no converged design.
#[derive(Debug, Clone, PartialEq)]
pub enum RemezError<E> {
    /// The reference still moved after [`RemezOptions::max_iterations`] iterations. The
    /// design from the last one is attached.
    NotConverged(Remez<E>),
    /// The weighted error stopped alternating often enough to form a reference (round-off
    /// has taken over: too many taps for the precision, or a degenerate specification).
    LostAlternation,
}

/// A minimax design of `taps` taps: over each band `bands[b] = [f1, f2]` (Hz, `0 <= f1 <
/// f2 <= sample_rate / 2`, in increasing order, not touching) the amplitude approximates
/// the line from `desired[b][0]` at `f1` to `desired[b][1]` at `f2` (scipy's constant
/// `desired` is `[d, d]`), with the error weighted by `weight[b]`. As
/// `scipy.signal.remez(type='bandpass')` for [`Symmetry::Even`] and `type='hilbert'` for
/// [`Symmetry::Odd`].
///
/// The design runs in the element type of `V`, and the error over the dense frequency grid
/// (the bulk of the work) is evaluated with grid points in the lanes of `V`: pass the
/// widest native vector of the element type (e.g. `f64xN` inside a dispatch), or a
/// 1-lane `Vector<f64>` for a scalar run. A composite such as `Compensated` designs in its
/// own precision.
///
/// # Errors
///
/// [`RemezError`]: no convergence within the iteration limit, or lost alternation.
///
/// # Panics
///
/// If the slices differ in length, `taps < 2` (`< 3` for odd symmetry), a band is out of
/// order or out of range, or the grid has fewer points than the design has coefficients.
// RULE ZERO: scalar design in `V::Element`; `V` only picks the width of the dispatched
// `error_kernel`.
pub fn remez<V: FloatVector>(
    taps: usize,
    bands: &[[V::Element; 2]],
    desired: &[[V::Element; 2]],
    weight: &[V::Element],
    symmetry: Symmetry,
    sample_rate: V::Element,
) -> Result<Remez<V::Element>, RemezError<V::Element>>
where
    V::Element: ScalarMath,
{
    assert!(desired.len() == bands.len() && weight.len() == bands.len(), "one desired pair and weight per band");
    remez_with::<V>(taps, bands, symmetry, sample_rate, RemezOptions::default(), |b, f| {
        let [f1, f2] = bands[b];
        let [d1, d2] = desired[b];
        let t = if f2 > f1 { (f - f1) / (f2 - f1) } else { V::Element::ZERO };
        (t * (d2 - d1) + d1, weight[b])
    })
}

/// [`remez`] with the desired amplitude and weight given by `spec(band, frequency_hz) ->
/// (desired, weight)` on each grid point, and explicit options. A differentiator is
/// `(k f, w / f)` (relative error), as scipy's `type='differentiator'`.
///
/// # Errors
///
/// As [`remez`].
///
/// # Panics
///
/// As [`remez`].
// RULE ZERO: scalar design in `V::Element`; `V` only picks the width of the dispatched
// `error_kernel`.
pub fn remez_with<V: FloatVector>(
    taps: usize,
    bands: &[[V::Element; 2]],
    symmetry: Symmetry,
    sample_rate: V::Element,
    options: RemezOptions,
    spec: impl Fn(usize, V::Element) -> (V::Element, V::Element),
) -> Result<Remez<V::Element>, RemezError<V::Element>>
where
    V::Element: ScalarMath,
{
    design::<V::Element, V>(taps, bands, symmetry, sample_rate, options, spec)
}

/// [`remez_with`] in the element type `E` of `V`.
// RULE ZERO: scalar design in `E`; `V` only picks the width of the dispatched
// `error_kernel`.
fn design<E: FloatElement + ScalarMath, V: FloatVector<Element = E>>(
    taps: usize,
    bands: &[[E; 2]],
    symmetry: Symmetry,
    sample_rate: E,
    options: RemezOptions,
    spec: impl Fn(usize, E) -> (E, E),
) -> Result<Remez<E>, RemezError<E>> {
    let odd = symmetry == Symmetry::Odd;
    assert!(taps >= if odd { 3 } else { 2 }, "too few taps");
    assert!(!bands.is_empty(), "need a band");
    let nyq = sample_rate / int::<E>(2);
    for (b, &[f1, f2]) in bands.iter().enumerate() {
        assert!(E::ZERO <= f1 && f1 < f2 && f2 <= nyq, "band edges out of range");
        assert!(b == 0 || bands[b - 1][1] < f1, "bands must be increasing and not touch");
    }
    let rel: Vec<[E; 2]> = bands.iter().map(|&[a, b]| [a / sample_rate, b / sample_rate]).collect();
    let spec = |b: usize, f: E| spec(b, f * sample_rate);
    let mut iterations = 0;
    let design = solve_at_precision::<E, V>(taps, &rel, odd, options, &spec, &mut iterations);
    let to_hz = |mut d: Remez<E>| {
        for f in &mut d.extremal {
            *f = *f * sample_rate;
        }
        d.iterations = iterations;
        d
    };
    match design {
        Ok(d) => Ok(to_hz(d)),
        Err(RemezError::NotConverged(d)) => Err(RemezError::NotConverged(to_hz(d))),
        Err(e) => Err(e),
    }
}

/// [`solve`], falling back to shorter designs (zero-padded to `taps`) when the minimax
/// error is below the working precision. The taps are determined by the error's values on
/// the bands only, and when the bands cover little of the frequency axis that map is
/// ill-conditioned: the levelled values' rounding reaches the taps amplified by about
/// `$\rho^{r}$` (`$\rho$` growing as the bands shrink), along directions that barely
/// change the response on the bands but make the taps large, and rounding large taps
/// costs `$\epsilon \sum |h|$` on the bands. Once that exceeds the deviation, a design
/// with fewer coefficients is as accurate at the working precision and better
/// determined, so the coefficient count steps down while the bound of
/// [`precision_bound`] can still improve, and the best design is returned.
// RULE ZERO: scalar design in `E`; `V` only picks the width of the dispatched
// `error_kernel`.
fn solve_at_precision<E: FloatElement + ScalarMath, V: FloatVector<Element = E>>(
    taps: usize,
    bands: &[[E; 2]],
    odd: bool,
    options: RemezOptions,
    spec: &impl Fn(usize, E) -> (E, E),
    iterations: &mut usize,
) -> Result<Remez<E>, RemezError<E>> {
    let min_taps = if odd { 3 } else { 2 };
    // max |W D| at the band edges: the size of the weighted problem.
    let scale = bands.iter().enumerate().fold(E::ZERO, |m, (b, edges)| {
        edges.iter().fold(m, |m, &f| {
            let (d, w) = spec(b, f);
            max(m, abs(w * d))
        })
    });
    let first = solve::<E, V>(taps, bands, odd, options, spec, iterations);
    let mut t = taps;
    let mut current = first.clone();
    let mut best: Option<(E, Remez<E>, usize)> = None;
    loop {
        match &current {
            Ok(d) => {
                // Fewer coefficients only raise the deviation: once it alone exceeds the
                // best bound, nothing shorter can win.
                if best.as_ref().is_some_and(|b| d.deviation >= b.0) {
                    break;
                }
                let (peak, score) = precision_bound(d, bands, odd, spec);
                if best.as_ref().is_none_or(|b| score < b.0) {
                    // Report what the taps achieve: the levelled deviation, or (for a
                    // design refined off the grid, whose peaks are the levelled ones) the
                    // measured peak where it exceeds that by more than the response's own
                    // rounding. A grid design keeps its documented on-grid level.
                    let rounding = score - peak;
                    let deviation = if options.refine && peak > d.deviation + rounding { peak } else { d.deviation };
                    let honest = Remez { deviation, ..d.clone() };
                    best = Some((score, honest, t));
                }
                // Done once the taps' rounding no longer dominates the deviation.
                if score <= d.deviation + d.deviation {
                    break;
                }
            }
            // Not converging is reported as such, without retrying.
            // (unless the deviation is at round-off, where the reference wanders on noise).
            Err(RemezError::NotConverged(d)) if t == taps && d.deviation > scale * E::SQRT_EPSILON => return current,
            Err(_) => {}
        }
        let step = 2 * (coefficients(t, odd) / 16).max(1);
        if t < min_taps + step {
            break;
        }
        t -= step;
        current = solve::<E, V>(t, bands, odd, options, spec, iterations);
    }
    match best {
        Some((_, d, t)) => {
            let pad = (taps - t) / 2;
            let mut h = vec![E::ZERO; taps];
            h[pad..pad + t].copy_from_slice(&d.taps);
            Ok(Remez { taps: h, ..d })
        }
        None => match first {
            Ok(_) => Err(RemezError::LostAlternation),
            e => e,
        },
    }
}

/// The design's error as its taps actually realise it: the peak weighted error of the
/// taps' response on a dense sampling of the bands (the reference frequencies plus `8`
/// points per coefficient per band, edges included), and that peak plus
/// `$4 \epsilon \max W \sum |h|$` (the rounding of the response itself), the error the
/// design can be certified to at the working precision. At the precision floor the
/// levelled `$|\delta|$` can be far below what the rounded taps achieve, so designs are
/// compared, and reported, by the measured peak.
fn precision_bound<E: FloatElement + ScalarMath>(
    d: &Remez<E>,
    bands: &[[E; 2]],
    odd: bool,
    spec: &impl Fn(usize, E) -> (E, E),
) -> (E, E) {
    let n = d.taps.len();
    let l1 = d.taps.iter().fold(E::ZERO, |s, &h| s + abs(h));
    let noise = int::<E>(4) * E::EPSILON * l1;
    let mut wmax = E::ZERO;
    let mut peak = E::ZERO;
    let mut at = |b: usize, f: E| {
        let (dv, wv) = spec(b, f);
        // Taps are symmetric about c = (n - 1) / 2. With 2 (k - c) = 2k - (n - 1)
        // integral, A(f) = sum_k h_k cos(pi f (2k - n + 1)) (even) or
        // sum_k h_k sin(pi f (n - 1 - 2k)) (odd).
        let mut a = E::ZERO;
        for (k, &h) in d.taps.iter().enumerate() {
            let m = 2 * k as isize - (n as isize - 1);
            let arg = f * E::from_int(m as thermite::LargeInt);
            a = a + h * if odd { -arg.scalar_sin_pi() } else { arg.scalar_cos_pi() };
        }
        peak = max(peak, abs(wv * (dv - a)));
        wmax = max(wmax, abs(wv));
    };
    for &f in &d.extremal {
        let b = bands.iter().position(|&[_, hi]| f <= hi).unwrap_or(bands.len() - 1);
        at(b, f);
    }
    let per = 4 * coefficients(n, odd).max(1);
    for (b, &[lo, hi]) in bands.iter().enumerate() {
        for i in 0..=per {
            at(b, lo + (hi - lo) * int::<E>(i) / int::<E>(per));
        }
    }
    (peak, peak + wmax * noise)
}

/// The number of cosine coefficients `r` of a design.
#[thermite::no_panic]
fn coefficients(taps: usize, odd: bool) -> usize {
    if taps % 2 == 1 && !odd { taps / 2 + 1 } else { taps / 2 }
}

/// The design in relative frequency (`f` in 0...1/2), extremal frequencies relative.
// RULE ZERO: scalar design in `E`; `V` only picks the width of the dispatched
// `error_kernel`.
fn solve<E: FloatElement + ScalarMath, V: FloatVector<Element = E>>(
    taps: usize,
    bands: &[[E; 2]],
    odd: bool,
    options: RemezOptions,
    spec: &impl Fn(usize, E) -> (E, E),
    iterations: &mut usize,
) -> Result<Remez<E>, RemezError<E>> {
    let r = coefficients(taps, odd);
    let grid = Grid::new(taps, bands, odd, options.grid_density, spec, V::LANES);
    assert!(grid.f.len() > r, "grid too small for the number of taps");
    let start = if r > options.scaling_above {
        // Same type at about half the coefficients (taps - 2 r keeps the parity), on its
        // grid only: its reference is just a start.
        let half_taps = taps - 2 * (r - r / 2);
        let coarse = RemezOptions { refine: false, ..options };
        let small = match solve::<E, V>(half_taps, bands, odd, coarse, spec, iterations) {
            Ok(d) | Err(RemezError::NotConverged(d)) => Some(d),
            Err(RemezError::LostAlternation) => None,
        };
        small.map_or_else(|| uniform(grid.f.len(), r), |d| grid.rescale(&d.extremal, bands, r + 1))
    } else {
        uniform(grid.f.len(), r)
    };
    let (level, ext, converged) = exchange::<E, V>(taps, odd, &grid, start, options.max_iterations, iterations)?;
    let on_grid = |level: Level<E>| Remez {
        taps: taps_from::<E, V>(&level, taps, odd),
        deviation: abs(level.delta),
        extremal: ext.iter().map(|&i| grid.f[i]).collect(),
        iterations: 0,
    };
    if !converged {
        return Err(RemezError::NotConverged(on_grid(level)));
    }
    if options.refine && level.delta != E::ZERO {
        match refine::<E, V>(taps, odd, &grid, &ext, spec, options.max_iterations, iterations) {
            Ok(Some((level, f))) => Ok(Remez {
                taps: taps_from::<E, V>(&level, taps, odd),
                deviation: abs(level.delta),
                extremal: f,
                iterations: 0,
            }),
            Ok(None) => Err(RemezError::NotConverged(on_grid(level))),
            Err(()) => Err(RemezError::LostAlternation),
        }
    } else {
        Ok(on_grid(level))
    }
}

/// The equispaced initial reference of the 1973 program.
fn uniform(points: usize, r: usize) -> Vec<usize> {
    let mut ext: Vec<usize> = (0..r).map(|j| j * (points - 1) / r).collect();
    ext.push(points - 1);
    ext
}

/// The dense grid: relative frequencies, `x = cos 2 pi f` (as [`Abscissa`] columns), and
/// the desired value and weight of the cosine problem. The columns `u`, `v`, `d`, `w` are
/// padded with copies of the last point to [`padded_len`], so the error kernel
/// only sees full vectors. `f.len()` is the real point count.
struct Grid<E> {
    f: Vec<E>,
    u: Vec<E>,
    v: Vec<E>,
    d: Vec<E>,
    w: Vec<E>,
    /// Index of each band's first point, and one past the last.
    band_start: Vec<usize>,
}

/// Grid columns are padded to a multiple of this, or of a wider vector's lane count.
const PAD: usize = 16;

/// The least multiple of `max(PAD, lanes)` that is at least `n`. Lane counts are powers of two,
/// so `lanes` divides it.
#[thermite::no_panic]
fn padded_len(n: usize, lanes: usize) -> usize {
    let unit = if lanes > PAD { lanes } else { PAD };
    n.div_ceil(unit) * unit
}

impl<E: FloatElement + ScalarMath> Grid<E> {
    /// scipy's grid: spacing `0.5 / (density r)` from each band's lower edge, the last
    /// point at or below the upper edge moved onto it. For odd symmetry a first point
    /// below one spacing moves up to it (`Q(0) = 0`), and for types II and III a last
    /// point within one spacing of 1/2 is dropped (`Q(1/2) = 0`).
    /// The columns are padded for vectors of `lanes` lanes ([`padded_len`]).
    fn new(
        taps: usize,
        bands: &[[E; 2]],
        odd: bool,
        density: usize,
        spec: &impl Fn(usize, E) -> (E, E),
        lanes: usize,
    ) -> Self {
        let r = coefficients(taps, odd);
        let delf = E::FRAC_1_2 / int::<E>(density * r);
        let (mut f, mut d, mut w) = (Vec::new(), Vec::new(), Vec::new());
        let mut band_start = Vec::with_capacity(bands.len() + 1);
        for (b, &[lo, hi]) in bands.iter().enumerate() {
            band_start.push(f.len());
            let base = if odd && b == 0 && lo < delf { delf } else { lo };
            let mut i = 0;
            loop {
                let p = base + int::<E>(i) * delf;
                if p > hi {
                    break;
                }
                f.push(p);
                i += 1;
            }
            // The last point at or below the upper edge moves onto it.
            if f.len() > band_start[b] {
                let last = f.len() - 1;
                f[last] = hi;
            } else {
                f.push(hi);
            }
            for &p in &f[band_start[b]..] {
                let (dv, wv) = spec(b, p);
                d.push(dv);
                w.push(wv);
            }
        }
        // Types II and III vanish at f = 1/2.
        if (taps % 2 == 1) == odd && f.last().is_some_and(|&p| p > E::FRAC_1_2 - delf) {
            f.pop();
            d.pop();
            w.pop();
        }
        band_start.push(f.len());
        let padded = padded_len(f.len(), lanes);
        let (mut u, mut v) = (Vec::with_capacity(padded), Vec::with_capacity(padded));
        for i in 0..f.len() {
            let q = q_factor(f[i], taps, odd);
            d[i] = d[i] / q;
            w[i] = w[i] * q;
            let x = Abscissa::at(f[i]);
            u.push(x.u);
            v.push(x.v);
        }
        if let Some(last) = f.len().checked_sub(1) {
            for col in [&mut u, &mut v, &mut d, &mut w] {
                col.resize(padded, col[last]);
            }
        }
        Self {
            f,
            u,
            v,
            d,
            w,
            band_start,
        }
    }

    /// The round-off floor of the weighted error on the grid, `4 eps max|w| max|d|` (of
    /// the cosine problem): `P` is about as large as `d`, evaluating it costs a few ulps of
    /// that, and the weight scales it.
    fn noise(&self) -> E {
        let n = self.f.len();
        let wmax = self.w[..n].iter().fold(E::ZERO, |m, &w| max(m, abs(w)));
        let dmax = self.d[..n].iter().fold(E::ZERO, |m, &d| max(m, abs(d)));
        int::<E>(4) * E::EPSILON * wmax * dmax
    }

    /// The abscissa of point `i`.
    fn x(&self, i: usize) -> Abscissa<E> {
        Abscissa {
            u: self.u[i],
            v: self.v[i],
        }
    }

    /// `err[i] = w_i (d_i - P(x_i))` at every (padded) grid point.
    // RULE ZERO: forwards to the dispatched `error_kernel`; no `V` arithmetic.
    fn error<V: FloatVector<Element = E>>(&self, level: &Level<E>, err: &mut Vec<E>) {
        err.resize(self.u.len(), E::ZERO);
        error_kernel::<V>([&self.u, &self.v, &self.d, &self.w], [&level.u, &level.v, &level.a, &level.y], err);
    }

    /// `count` reference indices from a smaller design's extremal frequencies `old`:
    /// each band keeps its share of the points, placed by interpolating the old points'
    /// positions in that band, then snapped to distinct grid points.
    fn rescale(&self, old: &[E], bands: &[[E; 2]], count: usize) -> Vec<usize> {
        let nb = bands.len();
        let mut per_band: Vec<Vec<E>> = vec![Vec::new(); nb];
        for &f in old {
            let b = bands.iter().position(|&[_, hi]| f <= hi).unwrap_or(nb - 1);
            per_band[b].push(f);
        }
        // Shares proportional to the old counts, totalling `count`.
        let total_old = old.len().max(1);
        let mut share: Vec<usize> = per_band.iter().map(|p| p.len() * count / total_old).collect();
        let mut assigned: usize = share.iter().sum();
        let mut b = 0;
        while assigned < count {
            if !per_band[b % nb].is_empty() || share.iter().all(|&s| s == 0) {
                share[b % nb] += 1;
                assigned += 1;
            }
            b += 1;
        }
        let mut ext = Vec::with_capacity(count);
        for (b, pts) in per_band.iter().enumerate() {
            let (start, end) = (self.band_start[b], self.band_start[b + 1]);
            if end == start {
                continue;
            }
            let n_new = share[b];
            for i in 0..n_new {
                let f = if pts.len() >= 2 && n_new >= 2 {
                    // Position i of n_new along the old points' piecewise-linear map.
                    let u = int::<E>(i) * int::<E>(pts.len() - 1) / int::<E>(n_new - 1);
                    let mut k = 0;
                    while k + 2 < pts.len() && int::<E>(k + 1) <= u {
                        k += 1;
                    }
                    let t = u - int::<E>(k);
                    pts[k] + t * (pts[k + 1] - pts[k])
                } else {
                    let [lo, hi] = bands[b];
                    lo + (hi - lo) * int::<E>(i) / int::<E>(n_new.max(2) - 1)
                };
                let j = start + self.f[start..end].partition_point(|&g| g < f);
                ext.push(j.min(end - 1));
            }
        }
        // Distinct, increasing grid indices.
        ext.sort_unstable();
        let points = self.f.len();
        for i in 1..ext.len() {
            if ext[i] <= ext[i - 1] {
                ext[i] = ext[i - 1] + 1;
            }
        }
        let mut i = ext.len();
        while i > 0 && ext[i - 1] >= points - (ext.len() - i) {
            ext[i - 1] = points - (ext.len() - i) - 1;
            i -= 1;
        }
        for i in (0..ext.len().saturating_sub(1)).rev() {
            if ext[i] >= ext[i + 1] {
                ext[i] = ext[i + 1] - 1;
            }
        }
        ext
    }
}

/// `Q(f)` of the type: 1, `cos pi f`, `sin 2 pi f` or `sin pi f`.
#[thermite::no_panic]
fn q_factor<E: FloatElement + ScalarMath>(f: E, taps: usize, odd: bool) -> E {
    match (taps % 2 == 1, odd) {
        (true, false) => E::ONE,
        (false, false) => f.scalar_cos_pi(),
        (true, true) => (f + f).scalar_sin_pi(),
        (false, true) => f.scalar_sin_pi(),
    }
}

/// The leveled interpolant on a reference: nodes (the [`Abscissa`] `u` and `v` as
/// columns), normalized barycentric weights, ordinates, and the deviation.
struct Level<E> {
    u: Vec<E>,
    v: Vec<E>,
    a: Vec<E>,
    y: Vec<E>,
    /// The weights of the cosine problem at the nodes.
    w: Vec<E>,
    delta: E,
}

impl<E: FloatElement + ScalarMath> Level<E> {
    fn on_grid(grid: &Grid<E>, ext: &[usize]) -> Self {
        let pick = |v: &[E]| ext.iter().map(|&i| v[i]).collect::<Vec<E>>();
        let x = ext.iter().map(|&i| grid.x(i)).collect();
        Self::new(x, &pick(&grid.d), &pick(&grid.w))
    }

    /// Levels the error on nodes `x` with desired values `d` and weights `w` (of the
    /// cosine problem).
    fn new(x: Vec<Abscissa<E>>, d: &[E], w: &[E]) -> Self {
        let n = x.len();
        // `1 / prod_{i != j} (x_j - x_i)` as a mantissa in `[2^-20, 2^20)` times
        // `2^(20 e_j)`: the product rounds once per factor (relative error about `n eps`),
        // where a sum of logarithms loses `eps |sum ln|` (about `1e-13` at 80 nodes) and
        // with it the level. Rescaling by powers of two is exact (`2^20` is an exact
        // integer in `f32` too). The weights are then scaled by the largest.
        let big = int::<E>(1 << 20);
        let small = E::ONE / big;
        let mut inv = vec![E::ZERO; n];
        let mut ex = vec![0i64; n];
        for j in 0..n {
            let (mut p, mut k, mut sg) = (E::ONE, 0i64, false);
            for i in 0..n {
                if i != j {
                    let d = x[j].minus(x[i]);
                    sg ^= d < E::ZERO;
                    p = p * abs(d);
                    while p >= big {
                        p = p * small;
                        k += 1;
                    }
                    while p < small && p > E::ZERO {
                        p = p * big;
                        k -= 1;
                    }
                }
            }
            let q = E::ONE / p;
            (inv[j], ex[j]) = (if sg { -q } else { q }, -k);
        }
        let top = ex.iter().copied().max().unwrap_or(0);
        let a: Vec<E> = (0..n)
            .map(|j| {
                let mut v = inv[j];
                for _ in ex[j]..top {
                    v = v * small;
                }
                v
            })
            .collect();
        let (mut num, mut den) = (E::ZERO, E::ZERO);
        for j in 0..n {
            num = a[j].mul_add(d[j], num);
            let t = a[j] / w[j];
            den = if j % 2 == 0 { den + t } else { den - t };
        }
        let delta = num / den;
        let y = (0..n)
            .map(|j| {
                let t = delta / w[j];
                if j % 2 == 0 { d[j] - t } else { d[j] + t }
            })
            .collect();
        let u = x.iter().map(|p| p.u).collect();
        let v = x.iter().map(|p| p.v).collect();
        Self { u, v, a, y, w: w.to_vec(), delta }
    }

    /// `P` at each relative frequency of `f` by the second barycentric form, into
    /// `out[..f.len()]` (`out` is resized to [`padded_len`]).
    // RULE ZERO: scalar staging, then the dispatched `error_kernel`; no `V` arithmetic.
    fn eval_many<V: FloatVector<Element = E>>(&self, f: &[E], out: &mut Vec<E>) {
        let padded = padded_len(f.len(), V::LANES);
        let (mut u, mut v) = (Vec::with_capacity(padded), Vec::with_capacity(padded));
        for &p in f {
            let x = Abscissa::at(p);
            u.push(x.u);
            v.push(x.v);
        }
        if let Some(last) = f.len().checked_sub(1) {
            u.resize(padded, u[last]);
            v.resize(padded, v[last]);
        }
        // w (d - P) with d = 0, w = -1 is P exactly.
        let d = vec![E::ZERO; padded];
        let w = vec![-E::ONE; padded];
        out.resize(padded, E::ZERO);
        error_kernel::<V>([&u, &v, &d, &w], [&self.u, &self.v, &self.a, &self.y], out);
    }
}

/// The exchange on the grid: the last leveled interpolant, its reference, and whether the
/// reference stopped moving.
// RULE ZERO: scalar exchange in `E`; `V` only picks the width of the dispatched
// `error_kernel`.
fn exchange<E: FloatElement + ScalarMath, V: FloatVector<Element = E>>(
    taps: usize,
    odd: bool,
    grid: &Grid<E>,
    mut ext: Vec<usize>,
    max_iterations: usize,
    iterations: &mut usize,
) -> Result<(Level<E>, Vec<usize>, bool), RemezError<E>> {
    let r = coefficients(taps, odd);
    let points = grid.f.len();
    let mut err = vec![E::ZERO; points];
    let noise = grid.noise();
    let mut iter = 0;
    let mut prev = Vec::new();
    loop {
        let level = Level::on_grid(grid, &ext);
        *iterations += 1;
        iter += 1;
        grid.error::<V>(&level, &mut err);
        let peak = err[..points].iter().fold(E::ZERO, |m, &e| max(m, abs(e)));
        if peak <= abs(level.delta) + noise {
            // Level to round-off (possibly all of it round-off, where it need not
            // alternate any more): the design is optimal at the working precision.
            return Ok((level, ext, true));
        }
        let Some(next) = extrema(grid, &err, r + 1) else {
            // No alternating set left: if the error is within a few round-off floors the
            // peaks are evaluation noise (the barycentric form's own rounding exceeds
            // `noise` by the Lebesgue constant), so the design is as good as this
            // precision allows. Otherwise alternation was really lost.
            if peak <= abs(level.delta) + int::<E>(16) * noise {
                return Ok((level, ext, true));
            }
            return Err(RemezError::LostAlternation);
        };
        // Optimal on the grid: the reference stopped moving (or swaps between two sets, as
        // ties between equal peaks can make it), or no grid error exceeds the levelled one.
        let done = next == ext
            || next == prev
            || level.delta == E::ZERO
            || peak <= abs(level.delta) * (E::ONE + E::EPSILON * int::<E>(64));
        if done || iter >= max_iterations {
            return Ok((level, ext, done));
        }
        prev = core::mem::replace(&mut ext, next);
    }
}

/// A refined design: the levelled interpolant and its reference frequencies.
type Refined<E> = (Level<E>, Vec<E>);

/// The exchange off the grid: each round levels the error on the current reference,
/// picks the alternating peaks on the grid as [`exchange`] does, and moves each to the
/// error's continuous local extremum between its grid neighbours (golden-section search),
/// until the peaks are level to a few hundred ulps, or stop levelling on round-off: the
/// minimax design on the bands themselves rather than on the grid. `Ok(None)` if they
/// stall before they are level to half the precision, `Err` if the error stops
/// alternating.
// RULE ZERO: scalar Newton refinement in `E`; `V` only picks the width of the
// dispatched `error_kernel`.
fn refine<E: FloatElement + ScalarMath, V: FloatVector<Element = E>>(
    taps: usize,
    odd: bool,
    grid: &Grid<E>,
    ext: &[usize],
    spec: &impl Fn(usize, E) -> (E, E),
    max_iterations: usize,
    iterations: &mut usize,
) -> Result<Option<Refined<E>>, ()> {
    let n = ext.len();
    let band_of = |i: usize| grid.band_start.partition_point(|&s| s <= i) - 1;
    let mut band: Vec<usize> = ext.iter().map(|&i| band_of(i)).collect();
    let mut f: Vec<E> = ext.iter().map(|&i| grid.f[i]).collect();
    let mut err = vec![E::ZERO; grid.f.len()];
    let tol = E::EPSILON * int::<E>(256);
    let noise = grid.noise();
    let inf = E::ONE / E::ZERO;
    let mut last = inf;
    let mut best = None;
    for _ in 0..max_iterations {
        let (mut x, mut d, mut w) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
        for k in 0..n {
            let (dv, wv) = spec(band[k], f[k]);
            let q = q_factor(f[k], taps, odd);
            x.push(Abscissa::at(f[k]));
            d.push(dv / q);
            w.push(wv * q);
        }
        let level = Level::new(x, &d, &w);
        *iterations += 1;
        grid.error::<V>(&level, &mut err);
        if abs(level.delta) <= noise {
            // The whole error is round-off (it need not alternate any more): nothing left
            // to level.
            return Ok(Some((level, f)));
        }
        let peaks = extrema(grid, &err, n).ok_or(())?;
        let mut peak = E::ZERO;
        let moved_band: Vec<usize> = peaks.iter().map(|&i| band_of(i)).collect();
        let sign: Vec<E> = peaks.iter().map(|&i| if err[i] > E::ZERO { E::ONE } else { -E::ONE }).collect();
        let lo: Vec<E> = (peaks.iter().zip(&moved_band))
            .map(|(&i, &b)| grid.f[if i > grid.band_start[b] { i - 1 } else { i }])
            .collect();
        let hi: Vec<E> = (peaks.iter().zip(&moved_band))
            .map(|(&i, &b)| grid.f[if i + 1 < grid.band_start[b + 1] { i + 1 } else { i }])
            .collect();
        let start: Vec<E> = peaks.iter().map(|&i| grid.f[i]).collect();
        // sign W (D - Q P) at points[k] in peak k's band, P for all points in one pass.
        let mut pbuf = Vec::new();
        let mut g = |points: &[E], out: &mut [E]| {
            level.eval_many::<V>(points, &mut pbuf);
            for k in 0..points.len() {
                let (dv, wv) = spec(moved_band[k], points[k]);
                out[k] = sign[k] * (wv * (dv - q_factor(points[k], taps, odd) * pbuf[k]));
            }
        };
        let (moved, values) = golden_max(&lo, &hi, &start, &mut g);
        for v in values {
            peak = max(peak, v);
        }
        // The levelled deviation bounds the optimum from below and the peak from above.
        let flat = (peak - abs(level.delta)) / peak;
        if flat <= tol || peak <= abs(level.delta) + noise {
            return Ok(Some((level, f)));
        }
        if flat >= last && last <= E::SQRT_EPSILON {
            // Stalled on round-off with the peaks level to half the precision: keep the
            // best reference.
            return Ok(best);
        }
        if flat < last {
            last = flat;
            best = Some((level, f));
        }
        (f, band) = (moved, moved_band);
    }
    Ok(best.filter(|_| last <= E::SQRT_EPSILON))
}

/// For each `k`, the maximum of `g_k` on `[lo[k], hi[k]]` near `start[k]` by
/// golden-section search, and its value, never worse than `g_k` at `start[k]` or at the
/// ends. The searches run in lockstep so that `g(points, values)`, which evaluates
/// `g_k(points[k])` for every `k`, sees one batch per step.
fn golden_max<E: FloatElement + ScalarMath>(
    lo: &[E],
    hi: &[E],
    start: &[E],
    g: &mut impl FnMut(&[E], &mut [E]),
) -> (Vec<E>, Vec<E>) {
    let n = lo.len();
    let mut best_p = start.to_vec();
    let mut best_v = vec![E::ZERO; n];
    g(&best_p, &mut best_v);
    let mut v = vec![E::ZERO; n];
    for ends in [lo, hi] {
        g(ends, &mut v);
        for k in 0..n {
            if v[k] > best_v[k] {
                (best_p[k], best_v[k]) = (ends[k], v[k]);
            }
        }
    }
    // (sqrt(5) - 1) / 2.
    let r = (int::<E>(5).scalar_sqrt() - E::ONE) * E::FRAC_1_2;
    let (mut a, mut b) = (lo.to_vec(), hi.to_vec());
    let mut x1: Vec<E> = (0..n).map(|k| b[k] - r * (b[k] - a[k])).collect();
    let mut x2: Vec<E> = (0..n).map(|k| a[k] + r * (b[k] - a[k])).collect();
    let (mut g1, mut g2) = (vec![E::ZERO; n], vec![E::ZERO; n]);
    g(&x1, &mut g1);
    g(&x2, &mut g2);
    // Which of x1 / x2 each search replaced this step, and the new point.
    let mut moved_up = vec![false; n];
    let mut p = vec![E::ZERO; n];
    for _ in 0..80 {
        for k in 0..n {
            moved_up[k] = g1[k] < g2[k];
            if moved_up[k] {
                (a[k], x1[k], g1[k]) = (x1[k], x2[k], g2[k]);
                x2[k] = a[k] + r * (b[k] - a[k]);
                p[k] = x2[k];
            } else {
                (b[k], x2[k], g2[k]) = (x2[k], x1[k], g1[k]);
                x1[k] = b[k] - r * (b[k] - a[k]);
                p[k] = x1[k];
            }
        }
        g(&p, &mut v);
        for k in 0..n {
            if moved_up[k] {
                g2[k] = v[k];
            } else {
                g1[k] = v[k];
            }
        }
    }
    for k in 0..n {
        if hi[k] > lo[k] {
            for (pk, vk) in [(x1[k], g1[k]), (x2[k], g2[k])] {
                if vk > best_v[k] {
                    (best_p[k], best_v[k]) = (pk, vk);
                }
            }
        }
    }
    (best_p, best_v)
}

/// The new reference: `count` alternating local extrema of the weighted error, keeping
/// the largest.
fn extrema<E: FloatElement>(grid: &Grid<E>, err: &[E], count: usize) -> Option<Vec<usize>> {
    let mut cand: Vec<usize> = Vec::new();
    for b in 0..grid.band_start.len() - 1 {
        let (start, end) = (grid.band_start[b], grid.band_start[b + 1]);
        for i in start..end {
            let e = err[i];
            let left = if i > start { err[i - 1] } else { E::ZERO };
            let right = if i + 1 < end { err[i + 1] } else { E::ZERO };
            let peak = if e > E::ZERO {
                e >= left && e >= right
            } else if e < E::ZERO {
                e <= left && e <= right
            } else {
                false
            };
            if !peak {
                continue;
            }
            // Same sign as the previous candidate: keep the larger.
            if let Some(&last) = cand.last()
                && (err[last] > E::ZERO) == (e > E::ZERO)
            {
                if abs(e) > abs(err[last]) {
                    *cand.last_mut().expect("nonempty") = i;
                }
                continue;
            }
            cand.push(i);
        }
    }
    let mag = |i: usize| abs(err[i]);
    while cand.len() > count {
        let excess = cand.len() - count;
        let last = cand.len() - 1;
        if excess == 1 {
            // Drop the smaller end.
            if mag(cand[0]) < mag(cand[last]) {
                cand.remove(0);
            } else {
                cand.pop();
            }
            continue;
        }
        let mut k = 0;
        for i in 1..cand.len() {
            if mag(cand[i]) < mag(cand[k]) {
                k = i;
            }
        }
        if k == 0 || k == last {
            cand.remove(k);
        } else {
            // Dropping one interior extremum and its smaller neighbour keeps alternation.
            let j = if mag(cand[k - 1]) < mag(cand[k + 1]) { k - 1 } else { k + 1 };
            cand.remove(k.max(j));
            cand.remove(k.min(j));
        }
    }
    (cand.len() == count).then_some(cand)
}

/// The taps from the leveled interpolant: `P` at `2r - 1` equispaced frequencies, its
/// cosine coefficients by the inverse transform, then the type's conversion.
// RULE ZERO: scalar transform in `E`; `V` only picks the width of the dispatched
// `error_kernel`.
fn taps_from<E: FloatElement + ScalarMath, V: FloatVector<Element = E>>(level: &Level<E>, taps: usize, odd: bool) -> Vec<E> {
    let r = coefficients(taps, odd);
    let nn = 2 * r - 1;
    // cos(2 pi j / nn), indexed by (k m) mod nn.
    let cos: Vec<E> = (0..nn).map(|j| (int::<E>(2 * j) / int::<E>(nn)).scalar_cos_pi()).collect();
    let freqs: Vec<E> = (0..r).map(|m| int::<E>(m) / int::<E>(nn)).collect();
    let mut p = Vec::new();
    level.eval_many::<V>(&freqs, &mut p);
    let mut alpha = vec![E::ZERO; r];
    for (k, a) in alpha.iter_mut().enumerate() {
        let mut s = p[0];
        for m in 1..r {
            let c = cos[(k * m) % nn];
            s = (c + c).mul_add(p[m], s);
        }
        *a = if k == 0 { s } else { s + s } / int::<E>(nn);
    }
    if !reproduces(level, &alpha) {
        alpha = alpha_by_solve(level, r);
    }
    let at =|k: usize| if k < r { alpha[k] } else { E::ZERO };
    let half = |v: E| v / int::<E>(2);
    let mut h = vec![E::ZERO; taps];
    match (taps % 2 == 1, odd) {
        (true, false) => {
            let m = r - 1;
            h[m] = alpha[0];
            for k in 1..r {
                h[m - k] = half(alpha[k]);
                h[m + k] = h[m - k];
            }
        }
        (false, false) => {
            // b_j = (alpha_{j-1} + alpha_j) / 2, b_1 = alpha_0 + alpha_1 / 2.
            for j in 1..=r {
                let b = if j == 1 { alpha[0] + half(at(1)) } else { half(at(j - 1) + at(j)) };
                h[r - j] = half(b);
                h[r - 1 + j] = h[r - j];
            }
        }
        (true, true) => {
            // c_j = (alpha_{j-1} - alpha_{j+1}) / 2, c_1 = alpha_0 - alpha_2 / 2.
            let m = r;
            for j in 1..=r {
                let c = if j == 1 { alpha[0] - half(at(2)) } else { half(at(j - 1) - at(j + 1)) };
                h[m - j] = half(c);
                h[m + j] = -h[m - j];
            }
        }
        (false, true) => {
            // d_j = (alpha_{j-1} - alpha_j) / 2, d_1 = alpha_0 - alpha_1 / 2.
            for j in 1..=r {
                let d = if j == 1 { alpha[0] - half(at(1)) } else { half(at(j - 1) - at(j)) };
                h[r - j] = half(d);
                h[r - 1 + j] = -h[r - j];
            }
        }
    }
    h
}

/// `x = cos 2 pi f` of node `j`, from whichever of `u`, `v` is small.
fn node_x<E: FloatElement>(level: &Level<E>, j: usize) -> E {
    let (u, v) = (level.u[j], level.v[j]);
    if u < v { E::ONE - (u + u) } else { (v + v) - E::ONE }
}

/// `$\sum_k \alpha_k T_k(x)$` by Clenshaw's recurrence.
fn clenshaw<E: FloatElement>(alpha: &[E], x: E) -> E {
    let (mut b1, mut b2) = (E::ZERO, E::ZERO);
    for &a in alpha[1..].iter().rev() {
        let b = (x + x) * b1 - b2 + a;
        (b2, b1) = (b1, b);
    }
    x * b1 - b2 + alpha[0]
}

/// Whether the cosine coefficients reproduce the levelled values at the nodes to half
/// the deviation (plus their own rounding, `4 eps sum |alpha|`), weighted. They miss
/// when the bands cover little of the axis and the deviation is near round-off: the
/// equispaced samples of `P` that the inverse transform needs lie mostly outside the
/// bands, where the barycentric formula extrapolates the levelled values' rounding by a
/// factor growing geometrically with `r`.
fn reproduces<E: FloatElement>(level: &Level<E>, alpha: &[E]) -> bool {
    let l1 = alpha.iter().fold(E::ZERO, |s, &a| s + abs(a));
    let noise = int::<E>(4) * E::EPSILON * l1;
    let half = abs(level.delta) * E::FRAC_1_2;
    (0..level.y.len()).all(|j| {
        let res = abs(clenshaw(alpha, node_x(level, j)) - level.y[j]) * abs(level.w[j]);
        res <= half + noise * abs(level.w[j])
    })
}

/// The cosine coefficients from the interpolation conditions `$\sum_k \alpha_k T_k(x_j) =
/// y_j$` at the first `r` nodes, by Gaussian elimination with partial pivoting
/// (`$O(r^3)$`). Backward stability keeps the residual at the nodes at round-off however
/// ill-conditioned the coefficients are, so the response on the bands is right even
/// where [`taps_from`]'s inverse transform is not.
fn alpha_by_solve<E: FloatElement>(level: &Level<E>, r: usize) -> Vec<E> {
    let mut m = vec![E::ZERO; r * (r + 1)];
    for j in 0..r {
        let x = node_x(level, j);
        let row = &mut m[j * (r + 1)..(j + 1) * (r + 1)];
        let (mut t0, mut t1) = (E::ONE, x);
        for k in 0..r {
            row[k] = t0;
            (t0, t1) = (t1, (x + x) * t1 - t0);
        }
        row[r] = level.y[j];
    }
    let w = r + 1;
    for c in 0..r {
        let p = (c..r).fold(c, |b, i| if abs(m[i * w + c]) > abs(m[b * w + c]) { i } else { b });
        if p != c {
            for k in 0..w {
                m.swap(c * w + k, p * w + k);
            }
        }
        let piv = m[c * w + c];
        for i in c + 1..r {
            let f = m[i * w + c] / piv;
            if f != E::ZERO {
                for k in c..w {
                    m[i * w + k] = m[i * w + k] - f * m[c * w + k];
                }
            }
        }
    }
    let mut alpha = vec![E::ZERO; r];
    for c in (0..r).rev() {
        let mut s = m[c * w + r];
        for k in c + 1..r {
            s = s - m[c * w + k] * alpha[k];
        }
        alpha[c] = s / m[c * w + c];
    }
    alpha
}

/// `err[i] = w_i (d_i - P(x_i))` for grid columns `g = [u, v, d, w]` and the interpolant's
/// nodes `n = [u, v, a, y]`, lanes = grid points: the second barycentric form at
/// `V::LANES` points at once, the nodes broadcast one by one. `err.len()` is a
/// [`padded_len`], which `V::LANES` divides.
#[thermite::dispatch(V, outline)]
fn error_kernel<V: FloatVector>(g: [&[V::Element]; 4], n: [&[V::Element]; 4], err: &mut [V::Element]) {
    assert!(err.len().is_multiple_of(V::LANES), "grid padded to whole vectors");
    let [gu, gv, gd, gw] = g;
    let [nu, nv, na, ny] = n;
    let len = err.len();
    let (gu, gv, gd, gw) = (&gu[..len], &gv[..len], &gd[..len], &gw[..len]);
    let k = nu.len();
    let (nv, na, ny) = (&nv[..k], &na[..k], &ny[..k]);
    let mut i = 0;
    while i + V::LANES <= len {
        let r = i..i + V::LANES;
        let u = V::from_slice(&gu[r.clone()]);
        let v = V::from_slice(&gv[r.clone()]);
        let (mut num, mut den, mut exact, mut hit) = (V::ZERO, V::ZERO, V::ZERO, V::ZERO);
        for (((&uj, &vj), &aj), &yj) in nu.iter().zip(nv).zip(na).zip(ny) {
            let (uj, vj, yj) = (V::splat(uj), V::splat(vj), V::splat(yj));
            // Abscissa::minus per lane: (x_i - x_j) / 2 from whichever of u, v is small.
            let d = (u + uj).cmp_lt(V::ONE).select(uj - u, v - vj);
            let z = d.cmp_eq(V::ZERO);
            exact = z.select(yj, exact);
            hit = z.select(V::ONE, hit);
            let t = V::splat(aj) / d;
            num = t.mul_adde(yj, num);
            den += t;
        }
        // A grid point on a node takes the node's ordinate (the quotient there is NaN).
        let p = hit.cmp_eq(V::ONE).select(exact, num / den);
        let e = V::from_slice(&gw[r.clone()]) * (V::from_slice(&gd[r.clone()]) - p);
        e.copy_to_slice(&mut err[r]);
        i += V::LANES;
    }
}

#[thermite::no_panic]
fn int<E: FloatElement>(n: usize) -> E {
    E::from_int(n as thermite::LargeInt)
}

#[thermite::no_panic]
fn abs<E: FloatElement>(x: E) -> E {
    if x < E::ZERO { -x } else { x }
}


#[thermite::no_panic]
fn max<E: FloatElement>(a: E, b: E) -> E {
    if b > a { b } else { a }
}

/// `$x = \cos 2 \pi f$` held as `$u = \sin^2 \pi f$` and `$v = \cos^2 \pi f$` (`x = 1 - 2u =
/// 2v - 1`), so differences of nearby abscissas near `$x = \pm 1$` (where the reference
/// crowds at band edges at 0 and 1/2) keep their relative precision: `x` itself would
/// lose it to cancellation.
#[derive(Debug, Clone, Copy)]
struct Abscissa<E> {
    u: E,
    v: E,
}

#[thermite::no_panic_all]
impl<E: FloatElement + ScalarMath> Abscissa<E> {
    fn at(f: E) -> Self {
        let (s, c) = (f.scalar_sin_pi(), f.scalar_cos_pi());
        Self { u: s * s, v: c * c }
    }

    /// `(x_self - x_other) / 2`, from whichever of `u`, `v` is small for both.
    fn minus(self, other: Self) -> E {
        if self.u + other.u < E::ONE { other.u - self.u } else { self.v - other.v }
    }
}
