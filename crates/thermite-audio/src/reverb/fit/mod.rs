//! Fitting reverb models to measured impulse responses (feature `alloc`).
//!
//! - [`decay`]: each band's energy decay as one to three exponential slopes over a
//!   noise floor ([`fit_decay`], [`fit_octave_decays`]): decay times and levels free of
//!   the measurement's background noise, and where the decay sinks into it.
//! - [`mixing`]: where the response turns diffuse ([`mixing_time`]), the point a
//!   statistical tail can take over from the measurement.
//! - [`tone`]: octave gains matching a reverb's tail spectrum to the measured one at
//!   a chosen time ([`tone_correction_db`]), for an
//!   [`OctaveEq`](super::geq::OctaveEq) on the reverb's output.
//! - [`velvet`]: filtered velvet noise fitted through the band decays
//!   ([`fit_velvet`]): the measured spectrum and decays per segment, without its
//!   noise floor.
//!
//! Like [`analysis`](super::analysis), everything here is plain `f64` over slices,
//! run once at load time. The results configure the SIMD reverbs (decay times for
//! [`Fdn::set_octave_t30`](super::fdn::Fdn::set_octave_t30)).

use thermite::prelude::*;

pub mod decay;
pub mod mixing;
pub mod tone;
pub mod velvet;

pub use decay::{DecayFit, DecayFitOptions, MAX_SLOPES, Slope, fit_decay, fit_octave_decays, onset};
pub use mixing::{MixingOptions, mixing_time};
pub use tone::{octave_eq_band_gains_db, octave_eq_for_band_gains, tone_correction_db};
pub use velvet::fit_velvet;

/// Most parameters [`levenberg_marquardt`] fits.
pub(crate) const MAX_PARAMS: usize = 2 * MAX_SLOPES + 1;

/// Cost `sum r^2`, gradient `J^T r` and Gauss-Newton matrix `J^T J` at a point.
pub(crate) type Eval = (f64, [f64; MAX_PARAMS], [[f64; MAX_PARAMS]; MAX_PARAMS]);

/// Minimizes a sum of squares over the first `n` entries of `x` by Levenberg-Marquardt
/// (Marquardt's diagonal scaling), from `eval`'s exact Jacobian. Stops when a step
/// lowers the cost by less than `1e-13` relative, or after `iterations` steps. Returns
/// the final cost.
pub(crate) fn levenberg_marquardt(
    x: &mut [f64; MAX_PARAMS],
    n: usize,
    iterations: usize,
    mut eval: impl FnMut(&[f64; MAX_PARAMS]) -> Eval,
) -> f64 {
    let (mut cost, mut g, mut a) = eval(x);
    let mut lambda = 1e-3;
    for _ in 0..iterations {
        let (xn, (cn, gn, an)) = loop {
            let mut m = a;
            for i in 0..n {
                m[i][i] += lambda * (a[i][i] + 1e-12);
            }
            let mut rhs = [0.0; MAX_PARAMS];
            for i in 0..n {
                rhs[i] = -g[i];
            }
            if let Some(step) = cholesky_solve(&mut m, &mut rhs, n) {
                let mut xn = *x;
                for i in 0..n {
                    xn[i] += step[i];
                }
                let e = eval(&xn);
                if e.0.is_finite() && e.0 <= cost {
                    break (xn, e);
                }
            }
            lambda *= 10.0;
            if lambda > 1e12 {
                return cost;
            }
        };
        let done = cost - cn <= 1e-13 * cost;
        (*x, cost, g, a) = (xn, cn, gn, an);
        lambda = (lambda * 0.1).max(1e-12);
        if done {
            break;
        }
    }
    cost
}

/// Solves `m s = rhs` for symmetric positive definite `m` (its leading `n x n` block)
/// by Cholesky, overwriting both, or `None` if `m` is not positive definite.
fn cholesky_solve(
    m: &mut [[f64; MAX_PARAMS]; MAX_PARAMS],
    rhs: &mut [f64; MAX_PARAMS],
    n: usize,
) -> Option<[f64; MAX_PARAMS]> {
    for j in 0..n {
        let mut d = m[j][j];
        for k in 0..j {
            d -= m[j][k] * m[j][k];
        }
        if !(d > 0.0) {
            return None;
        }
        let d = d.scalar_sqrt();
        m[j][j] = d;
        for i in j + 1..n {
            let mut s = m[i][j];
            for k in 0..j {
                s -= m[i][k] * m[j][k];
            }
            m[i][j] = s / d;
        }
    }
    // L y = rhs, then L^T s = y.
    for i in 0..n {
        let mut s = rhs[i];
        for k in 0..i {
            s -= m[i][k] * rhs[k];
        }
        rhs[i] = s / m[i][i];
    }
    for i in (0..n).rev() {
        let mut s = rhs[i];
        for k in i + 1..n {
            s -= m[k][i] * rhs[k];
        }
        rhs[i] = s / m[i][i];
    }
    Some(*rhs)
}
