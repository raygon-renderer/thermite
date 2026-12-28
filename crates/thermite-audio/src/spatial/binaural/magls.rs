//! The MagLS filter design.

use alloc::vec;
use alloc::vec::Vec;

use thermite::math::TranscendentalMath;
use thermite::prelude::*;
use thermite_dual::DualValue;
use thermite_special::RealSpecialMath;

use super::bilateral::Bilateral;
use super::decoder::DecoderFilters;
use super::hrirs::{Hrirs, area_weights};
use super::imagls::{IMagLs, Problem, refine};
use thermite_dsp::conv::FftBackend;
use crate::spatial::ambisonics::Encoder;

/// Where each bin's MagLS phase search starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MagLsStart {
    /// The same bin's least squares fit. Measured on MIT KEMAR at order 3: interaural
    /// level differences within 1 dB of the measurements around most of the horizontal
    /// plane and 1.15 dB mean octave-band error, against 1.6 dB and 3.4 dB from
    /// [`PreviousBin`](Self::PreviousBin).
    LeastSquares,
    /// The previous bin's solution, continuing its phases across frequency (the original
    /// formulation). On KEMAR the search drifts into phases that cancel at shadowed
    /// directions: a 10-16 dB hole in the far ear at 2-4 kHz, so lateral sources come out
    /// about 3 dB too wide.
    PreviousBin,
}

/// MagLS design settings.
#[derive(Debug, Clone, Copy)]
pub struct MagLs {
    /// Frequency (Hz) above which only magnitudes are fitted.
    pub cutoff: f64,
    /// Filter length in taps.
    pub len: usize,
    /// Phase / fit alternations per bin above the cutoff.
    pub iterations: usize,
    /// Tikhonov term added to the normal matrix, relative to its mean diagonal.
    pub regularization: f64,
    /// Where each bin's phase search starts.
    pub start: MagLsStart,
    /// Remove each ear's median HRIR delay (the peak's position) before fitting and
    /// restore it after, so the phases the fit sees wrap less (as eMagLS, Deppisch et
    /// al., "End-to-end magnitude least squares binaural rendering", 2021).
    pub remove_delay: bool,
    /// Above the cutoff, weight degree `l` by its max-rE gain (rescaled per bin to keep
    /// the diffuse-field energy), trading spatial sharpness for smaller sidelobes.
    pub max_re: bool,
    /// Above the cutoff, correct both ears' filters so the decoder's diffuse-field 2 x 2
    /// covariance (each ear's energy and the interaural coherence) matches the HRIRs'
    /// (Zaunschirm, Schoerkhuber, Hoeldrich, "Binaural rendering of Ambisonic signals by
    /// head-related impulse response time alignment and a diffuse-field covariance
    /// constraint", JASA 2018). Uses [`Hrirs::weights`].
    pub covariance: bool,
    /// Interaural level difference (ILD) correction passes: after each design, every
    /// direction's per-third-octave ILD above the cutoff is compared with the HRIRs' and
    /// the quieter (contralateral) ear is corrected by [`ild_correction`](Self::ild_correction),
    /// then the filters are redesigned. Targets the ILDs a low order loses. 0 = off.
    pub ild_passes: usize,
    /// Fraction of each pass's ILD error (dB) applied.
    pub ild_step: f64,
    /// How each pass corrects the contralateral ear.
    pub ild_correction: IldCorrection,
    /// After the design, refine all bins above the cutoff jointly for magnitude, ILD
    /// and smoothness ([`IMagLs`]). Uses [`Hrirs::weights`] (else [`area_weights`]).
    pub imagls: Option<IMagLs>,
    /// Design for a bilateral bus ([`Bilateral`]): each ear's filters are fitted to
    /// HRTFs with that ear's propagation phase removed, to be fed by a bus centred on
    /// that ear. The resulting [`DecoderFilters`] are marked bilateral. On SADIE II D1
    /// at order 3 the interaural time difference error around the horizon falls from 139
    /// to 30 us (all directions 120 -> 20 us) with level and band ILD errors slightly
    /// lower. A 3 kHz cutoff reaches 25 us (12 us over all directions) for slightly
    /// higher level and ILD errors.
    pub bilateral: Option<Bilateral>,
}

/// How [`MagLs::ild_passes`] corrects the contralateral ear.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IldCorrection {
    /// Scale the ear's magnitude target by the error (McKenzie, Murphy, Kearney,
    /// "Interaural level difference optimization of binaural Ambisonic rendering",
    /// Applied Sciences 2019, adapted from virtual loudspeakers to per-band targets).
    Target,
    /// Raise the ear's weight in the fit by the error (iteratively reweighted least
    /// squares), so the quiet, shadowed ear's magnitudes count for more.
    Weight,
}

impl MagLs {
    /// 1.5 kHz cutoff, 16 iterations, regularization `1e-3`, each bin started from its
    /// least squares fit, one ILD weighting pass ([`IldCorrection::Weight`], step 1). No
    /// covariance constraint, delay removal (a no-op with the least squares start) or
    /// max-rE (worse on every measure).
    ///
    /// Chosen at order 3 against the measured HRIRs over every direction. Without the ILD
    /// pass, on MIT KEMAR (710 directions): mean third-octave level error 1.14 dB, per-band
    /// ILD error 1.47 dB, front/back spectral cue error 2.13 dB (2-16 kHz, horizontal
    /// pairs), diffuse-field interaural coherence error 0.066. The published formulation
    /// (2 kHz, previous-bin start, one pass) gives 5.02, 4.88, - and 0.126. The ILD pass
    /// takes KEMAR to 1.07, 1.25, 2.01 and 0.074 (horizontal broadband ILD mean error
    /// 0.99 -> 0.92 dB, interaural delay error 357 -> 304 us), and SADIE II D1 (1586
    /// directions) from 1.03, 1.32, 2.51, 0.051 to 0.97, 1.15, 2.65, 0.053 (broadband ILD
    /// at 90 degrees 13.9 -> 15.3 dB, measured 15.5), for about twice the design time.
    /// More passes overshoot. [`IldCorrection::Target`] lowers per-band ILD error too but
    /// narrows lateral sources. Turning on [`covariance`](Self::covariance) cuts the
    /// coherence error (KEMAR 0.009: wider, more enveloping diffuse sound) but costs
    /// front/back cues and level accuracy.
    #[inline(always)]
    pub fn new(len: usize) -> Self {
        Self {
            cutoff: 1500.0,
            len,
            iterations: 16,
            regularization: 1e-3,
            start: MagLsStart::LeastSquares,
            remove_delay: false,
            max_re: false,
            covariance: false,
            ild_passes: 1,
            ild_step: 1.0,
            ild_correction: IldCorrection::Weight,
            imagls: None,
            bilateral: None,
        }
    }

    /// Designs the order-`L` (`N` channel) decoder for `hrirs` ([`magls`]) as
    /// [`DecoderFilters`] at the HRIRs' sample rate, ready to run or to store.
    // RULE ZERO: only names `V` and forwards to `magls`.
    pub fn design<V, const L: usize, const N: usize>(&self, hrirs: &Hrirs<'_>, fft: &mut impl FftBackend<f64>) -> DecoderFilters<f64>
    where
        V: RealSpecialMath<Element = f64> + TranscendentalMath + DualValue,
    {
        let data = magls::<V, L, N>(hrirs, self, fft);
        DecoderFilters::from_parts(N, self.len, hrirs.sample_rate, data)
            .expect("magls returns 2 x N x len samples")
            .with_bilateral(self.bilateral.is_some())
    }
}

/// Third-octave bands from `cutoff` up to 20 kHz or 0.95 of Nyquist, as `(first bin,
/// end bin, centre Hz)`.
fn ild_bands(cutoff: f64, rate: f64, n_fft: usize, per_octave: f64) -> Vec<(usize, usize, f64)> {
    let top = 20_000.0f64.min(0.475 * rate);
    let bin = |f: f64| (f * n_fft as f64 / rate).round() as usize;
    let mut bands = Vec::new();
    let mut lo = cutoff.max(rate / n_fft as f64);
    let step = 2.0f64.powf(1.0 / per_octave);
    while lo * step <= top {
        let hi = lo * step;
        let (a, b) = (bin(lo), bin(hi));
        if b > a {
            bands.push((a, b, (lo * hi).scalar_sqrt()));
        }
        lo = hi;
    }
    bands
}

/// Per bin, the band gains to blend as `w0 g[j0] + w1 g[j1]`: linear in log frequency
/// between band centres, ramping from 0 at `cutoff` to the first centre, held above the
/// last.
fn ild_interpolation(
    bands: &[(usize, usize, f64)],
    cutoff: f64,
    rate: f64,
    n_fft: usize,
) -> Vec<(usize, usize, f64, f64)> {
    let bins = n_fft / 2 + 1;
    (0..bins)
        .map(|k| {
            let f = k as f64 * rate / n_fft as f64;
            let last = bands.len() - 1;
            if f <= cutoff {
                (0, 0, 0.0, 0.0)
            } else if f <= bands[0].2 {
                // From a cutoff of 0 the ramp has no start: full weight from bin 1.
                let ramp = if cutoff > 0.0 {
                    (f / cutoff).scalar_ln() / (bands[0].2 / cutoff).scalar_ln()
                } else {
                    1.0
                };
                (0, 0, ramp, 0.0)
            } else if f >= bands[last].2 {
                (last, last, 1.0, 0.0)
            } else {
                let j = bands.iter().rposition(|b| b.2 <= f).unwrap_or(0);
                let t = (f / bands[j].2).scalar_ln() / (bands[j + 1].2 / bands[j].2).scalar_ln();
                (j, j + 1, 1.0 - t, t)
            }
        })
        .collect()
}

/// SN3D spherical harmonics of every direction, `[direction][channel]`.
#[thermite::dispatch(V, outline)]
fn sh_matrix<V, const L: usize, const N: usize>(directions: &[[f64; 3]]) -> Vec<f64>
where
    V: RealSpecialMath<Element = f64>,
{
    let enc = Encoder::<V, L, N>::new();
    let l = V::LANES;
    let mut y = vec![0.0; directions.len() * N];
    for (b, chunk) in directions.chunks(l).enumerate() {
        let (mut x, mut yy, mut z) = (V::splat(1.0), V::ZERO, V::ZERO);
        for (j, d) in chunk.iter().enumerate() {
            x = x.insertv(j, d[0]);
            yy = yy.insertv(j, d[1]);
            z = z.insertv(j, d[2]);
        }
        enc.encode(x, yy, z, &mut y[b * l * N..][..chunk.len() * N]);
    }
    y
}

/// Cholesky factor (lower, row-major `n x n`) of the symmetric positive definite `a`.
fn cholesky(a: &[f64], n: usize) -> Vec<f64> {
    let mut c = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= c[i * n + k] * c[j * n + k];
            }
            c[i * n + j] = if i == j {
                assert!(s > 0.0, "normal matrix not positive definite");
                s.scalar_sqrt()
            } else {
                s / c[j * n + j]
            };
        }
    }
    c
}

/// Solves `c c^T x = b` in place.
fn cholesky_solve(c: &[f64], n: usize, b: &mut [f64]) {
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s -= c[i * n + k] * b[k];
        }
        b[i] = s / c[i * n + i];
    }
    for i in (0..n).rev() {
        let mut s = b[i];
        for k in i + 1..n {
            s -= c[k * n + i] * b[k];
        }
        b[i] = s / c[i * n + i];
    }
}

/// The least squares fit `H = (Y^T Y + lambda I)^-1 Y^T t` of a complex target `t`
/// (`tr`, `ti` per direction) into `hr`, `hi` (per channel).
fn fit(y: &[f64], chol: &[f64], n: usize, tr: &[f64], ti: &[f64], hr: &mut [f64], hi: &mut [f64]) {
    hr.fill(0.0);
    hi.fill(0.0);
    for (d, row) in y.chunks_exact(n).enumerate() {
        for k in 0..n {
            hr[k] += row[k] * tr[d];
            hi[k] += row[k] * ti[d];
        }
    }
    cholesky_solve(chol, n, hr);
    cholesky_solve(chol, n, hi);
}

/// Cholesky factor of the weighted normal matrix `Y^T W Y + lambda I`, `W = diag(w)`,
/// `lambda` = `regularization` times its mean diagonal.
fn weighted_normal(y: &[f64], n: usize, w: &[f64], regularization: f64) -> Vec<f64> {
    let mut g = vec![0.0; n * n];
    for (row, &wd) in y.chunks_exact(n).zip(w) {
        for i in 0..n {
            let a = wd * row[i];
            for j in 0..=i {
                g[i * n + j] += a * row[j];
            }
        }
    }
    let mean_diag = (0..n).map(|i| g[i * n + i]).sum::<f64>() / n as f64;
    for i in 0..n {
        g[i * n + i] += regularization * mean_diag;
        for j in 0..i {
            g[j * n + i] = g[i * n + j];
        }
    }
    cholesky(&g, n)
}

/// The weighted least squares fit `H = (Y^T W Y + lambda I)^-1 Y^T W t` with `chol` from
/// [`weighted_normal`].
#[allow(clippy::too_many_arguments)]
fn fit_weighted(y: &[f64], chol: &[f64], n: usize, w: &[f64], tr: &[f64], ti: &[f64], hr: &mut [f64], hi: &mut [f64]) {
    hr.fill(0.0);
    hi.fill(0.0);
    for (d, (row, &wd)) in y.chunks_exact(n).zip(w).enumerate() {
        for k in 0..n {
            hr[k] += wd * row[k] * tr[d];
            hi[k] += wd * row[k] * ti[d];
        }
    }
    cholesky_solve(chol, n, hr);
    cholesky_solve(chol, n, hi);
}

/// `Y H` per direction into `or`, `oi`.
fn reconstruct(y: &[f64], n: usize, hr: &[f64], hi: &[f64], or: &mut [f64], oi: &mut [f64]) {
    for (d, row) in y.chunks_exact(n).enumerate() {
        let (mut r, mut i) = (0.0, 0.0);
        for k in 0..n {
            r += row[k] * hr[k];
            i += row[k] * hi[k];
        }
        (or[d], oi[d]) = (r, i);
    }
}

/// The MagLS objective at one bin, `sum_d (|Y H|_d - |h|_d)^2`.
fn magnitude_error(y: &[f64], n: usize, hr: &[f64], hi: &[f64], mag: &[f64], scratch: &mut [f64]) -> f64 {
    let (or, oi) = scratch.split_at_mut(mag.len());
    reconstruct(y, n, hr, hi, or, oi);
    (0..mag.len())
        .map(|d| ((or[d] * or[d] + oi[d] * oi[d]).scalar_sqrt() - mag[d]).powi(2))
        .sum()
}

/// Designs binaural decoder filters for an order-`L` (`N = (L + 1)^2` channel) SN3D bus
/// from `hrirs`: least squares below `params.cutoff`, MagLS above. Returns `[ear][channel]
/// [tap]` (`2 N params.len` values, ear 0 left). `fft` sets the design resolution: its
/// length must be even and at least `hrirs.taps` and `params.len`. The filters are the
/// first `params.len` samples of each designed response, faded out over the last
/// quarter with a half Hann window.
///
/// `V` is any `f64` vector type, used for the spherical harmonics and the [`IMagLs`]
/// refinement (vectors across directions, run at `V`'s instruction set).
///
/// # Panics
///
/// If the HRIR arrays are not `directions x taps`, the FFT is too short, or the normal
/// matrix is singular (too few directions for the order).
// RULE ZERO: design-time f64 scalar code. `V` only reaches the dispatched `sh_matrix`
// and `imagls::refine`.
pub fn magls<V, const L: usize, const N: usize>(
    hrirs: &Hrirs<'_>,
    params: &MagLs,
    fft: &mut impl FftBackend<f64>,
) -> Vec<f64>
where
    V: RealSpecialMath<Element = f64> + TranscendentalMath + DualValue,
{
    let (d_n, taps, n_fft) = (hrirs.directions.len(), hrirs.taps, fft.len());
    assert!(
        hrirs.left.len() == d_n * taps && hrirs.right.len() == d_n * taps,
        "HRIRs must be directions x taps"
    );
    assert!(
        n_fft.is_multiple_of(2) && n_fft >= taps && n_fft >= params.len,
        "FFT too short"
    );
    let bins = n_fft / 2 + 1;
    let y = sh_matrix::<V, L, N>(hrirs.directions);

    // Normal matrix with Tikhonov regularization, factored once for every bin.
    let mut g = vec![0.0; N * N];
    for row in y.as_chunks::<N>().0 {
        for i in 0..N {
            for j in 0..N {
                g[i * N + j] += row[i] * row[j];
            }
        }
    }
    let mean_diag = (0..N).map(|i| g[i * N + i]).sum::<f64>() / N as f64;
    for i in 0..N {
        g[i * N + i] += params.regularization * mean_diag;
    }
    let chol = cholesky(&g, N);

    let mut out = vec![0.0; 2 * N * params.len];
    let mut time = vec![0.0; n_fft];
    // Spectra `[ear][direction][bin]`, and each ear's median peak position.
    let (mut hre, mut him) = (vec![0.0; 2 * d_n * bins], vec![0.0; 2 * d_n * bins]);
    let mut delay = [0usize; 2];
    for (ear, irs) in [hrirs.left, hrirs.right].into_iter().enumerate() {
        let mut peaks = Vec::with_capacity(d_n);
        for d in 0..d_n {
            let ir = &irs[d * taps..][..taps];
            peaks.push(
                (0..taps)
                    .max_by(|&a, &b| ir[a].abs().total_cmp(&ir[b].abs()))
                    .unwrap_or(0),
            );
            time.fill(0.0);
            time[..taps].copy_from_slice(ir);
            let at = (ear * d_n + d) * bins;
            fft.forward(&time, &mut hre[at..][..bins], &mut him[at..][..bins]);
        }
        if params.remove_delay {
            peaks.sort_unstable();
            delay[ear] = peaks[d_n / 2];
            for d in 0..d_n {
                let at = (ear * d_n + d) * bins;
                rotate(
                    &mut hre[at..][..bins],
                    &mut him[at..][..bins],
                    delay[ear] as f64 / n_fft as f64,
                );
            }
        }
        // Ear alignment: undo each direction's arrival-time offset at this ear (the
        // HRTF is the head-centred response shifted by it), leaving the response a
        // bus centred on the ear has to reproduce.
        if let Some(bi) = params.bilateral {
            for (d, dir) in hrirs.directions.iter().enumerate() {
                let at = (ear * d_n + d) * bins;
                let offset = bi.plane_wave_offset(ear, *dir) * hrirs.sample_rate;
                rotate(&mut hre[at..][..bins], &mut him[at..][..bins], offset / n_fft as f64);
            }
        }
    }

    // Diffuse-field power of each SN3D channel, and max-rE gains per channel.
    let mut diffuse = [0.0; N];
    let mut re_gain = [1.0; N];
    for (c, (dg, rg)) in diffuse.iter_mut().zip(&mut re_gain).enumerate() {
        let l = (c as f64).scalar_sqrt() as usize;
        *dg = 1.0 / (2 * l + 1) as f64;
        *rg = crate::spatial::ambisonics::max_re_weight::<f64>(L, l);
    }
    // Unweighted grids get approximate area weights, which the constraint needs to see
    // the diffuse field rather than the grid's sampling density.
    let computed = if hrirs.weights.is_none() && params.covariance {
        area_weights(hrirs.directions)
    } else {
        vec![1.0 / d_n as f64; d_n]
    };
    let weights = hrirs.weights.unwrap_or(&computed);
    assert_eq!(weights.len(), d_n, "one weight per direction");
    // The diffuse field on the grid: `G = sum_d w_d y_d y_d^T`.
    let mut gram = vec![0.0; N * N];
    if params.covariance {
        for (row, &w) in y.as_chunks::<N>().0.iter().zip(weights) {
            for i in 0..N {
                for j in 0..N {
                    gram[i * N + j] += w * row[i] * row[j];
                }
            }
        }
    }

    // ILD correction: per-band contralateral target gains or fit weights in dB,
    // `[ear][direction][band]`,
    // and the HRIRs' band energies `[ear][direction][band]`.
    let bands = if params.ild_passes > 0 {
        ild_bands(params.cutoff, hrirs.sample_rate, n_fft, 3.0)
    } else {
        Vec::new()
    };
    let passes = if bands.is_empty() { 0 } else { params.ild_passes };
    let b_n = bands.len();
    let interp = if passes > 0 {
        ild_interpolation(&bands, params.cutoff, hrirs.sample_rate, n_fft)
    } else {
        Vec::new()
    };
    let mut gain_db = vec![0.0; 2 * d_n * b_n];
    let band_energy = |re: &dyn Fn(usize, usize) -> (f64, f64), out: &mut [f64]| {
        out.fill(0.0);
        for (b, &(lo, hi, _)) in bands.iter().enumerate() {
            for k in lo..hi {
                for ed in 0..2 * d_n {
                    let (r, i) = re(ed, k);
                    out[ed * b_n + b] += r * r + i * i;
                }
            }
        }
    };
    let mut ref_energy = vec![0.0; 2 * d_n * b_n];
    if passes > 0 {
        band_energy(&|ed, k| (hre[ed * bins + k], him[ed * bins + k]), &mut ref_energy);
    }
    let mut dec_energy = vec![0.0; 2 * d_n * b_n];
    let mut dec_spec = (vec![0.0; 2 * d_n * bins], vec![0.0; 2 * d_n * bins]);

    // Fit `[ear][channel][bin]`, bin by bin. Magnitude bins start from `params.start`.
    let (mut fr, mut fi) = (vec![0.0; 2 * N * bins], vec![0.0; 2 * N * bins]);
    let (mut tr, mut ti, mut mag) = (vec![0.0; d_n], vec![0.0; d_n], vec![0.0; d_n]);
    let (mut or, mut oi) = (vec![0.0; d_n], vec![0.0; d_n]);
    let (mut hr, mut hi) = ([vec![0.0; N], vec![0.0; N]], [vec![0.0; N], vec![0.0; N]]);
    let (mut wts, mut chol_w) = (vec![1.0; d_n], Vec::new());
    for pass in 0..=passes {
        for k in 0..bins {
            let f = k as f64 * hrirs.sample_rate / n_fft as f64;
            let above = f >= params.cutoff && k != 0;
            for ear in 0..2 {
                for d in 0..d_n {
                    let at = (ear * d_n + d) * bins + k;
                    (tr[d], ti[d]) = (hre[at], him[at]);
                }
                // Per-direction ILD correction at this bin: a target gain or a fit weight.
                let weighted = above && pass > 0 && params.ild_correction == IldCorrection::Weight;
                if above && pass > 0 {
                    let (j0, j1, w0, w1) = interp[k];
                    for d in 0..d_n {
                        let g = &gain_db[(ear * d_n + d) * b_n..][..b_n];
                        let db = w0 * g[j0] + w1 * g[j1];
                        if weighted {
                            wts[d] = (db * (core::f64::consts::LN_10 / 10.0)).scalar_exp();
                        } else {
                            let s = (db * (core::f64::consts::LN_10 / 20.0)).scalar_exp();
                            tr[d] *= s;
                            ti[d] *= s;
                        }
                    }
                }
                if weighted {
                    chol_w = weighted_normal(&y, N, &wts, params.regularization);
                }
                let solve = |tr: &[f64], ti: &[f64], hr: &mut [f64], hi: &mut [f64]| {
                    if weighted {
                        fit_weighted(&y, &chol_w, N, &wts, tr, ti, hr, hi);
                    } else {
                        fit(&y, &chol, N, tr, ti, hr, hi);
                    }
                };
                let (hr, hi) = (&mut hr[ear], &mut hi[ear]);
                if !above || params.start == MagLsStart::LeastSquares {
                    solve(&tr, &ti, hr, hi);
                }
                if above {
                    for d in 0..d_n {
                        mag[d] = (tr[d] * tr[d] + ti[d] * ti[d]).scalar_sqrt();
                    }
                    for _ in 0..params.iterations.max(1) {
                        reconstruct(&y, N, hr, hi, &mut or, &mut oi);
                        for d in 0..d_n {
                            let r = (or[d] * or[d] + oi[d] * oi[d]).scalar_sqrt();
                            let (c, s) = if r > 0.0 { (or[d] / r, oi[d] / r) } else { (1.0, 0.0) };
                            (tr[d], ti[d]) = (mag[d] * c, mag[d] * s);
                        }
                        solve(&tr, &ti, hr, hi);
                    }
                    if params.max_re {
                        let energy = |hr: &[f64], hi: &[f64]| {
                            (0..N)
                                .map(|c| diffuse[c] * (hr[c] * hr[c] + hi[c] * hi[c]))
                                .sum::<f64>()
                        };
                        let before = energy(hr, hi);
                        for c in 0..N {
                            hr[c] *= re_gain[c];
                            hi[c] *= re_gain[c];
                        }
                        let after = energy(hr, hi);
                        let g = if after > 0.0 {
                            (before / after).scalar_sqrt()
                        } else {
                            1.0
                        };
                        hr.iter_mut().chain(hi.iter_mut()).for_each(|v| *v *= g);
                    }
                }
            }
            if above && params.covariance {
                covariance_constraint(&hre, &him, weights, d_n, bins, k, &gram, &mut hr, &mut hi);
            }
            for ear in 0..2 {
                for c in 0..N {
                    let at = (ear * N + c) * bins + k;
                    (fr[at], fi[at]) = (hr[ear][c], hi[ear][c]);
                }
                if pass < passes {
                    reconstruct(&y, N, &hr[ear], &hi[ear], &mut or, &mut oi);
                    for d in 0..d_n {
                        let at = (ear * d_n + d) * bins + k;
                        (dec_spec.0[at], dec_spec.1[at]) = (or[d], oi[d]);
                    }
                }
            }
        }
        if pass == passes {
            break;
        }
        // Move each direction's contralateral target by the band ILD error (dB, left over
        // right). Directions within 1 dB of the median plane are left alone.
        band_energy(
            &|ed, k| (dec_spec.0[ed * bins + k], dec_spec.1[ed * bins + k]),
            &mut dec_energy,
        );
        let tiny = 1e-30;
        for d in 0..d_n {
            for b in 0..b_n {
                let (l, r) = (d * b_n + b, (d_n + d) * b_n + b);
                let reference = 10.0 * ((ref_energy[l] + tiny) / (ref_energy[r] + tiny)).scalar_log10();
                if reference.abs() < 1.0 {
                    continue;
                }
                let decoded = 10.0 * ((dec_energy[l] + tiny) / (dec_energy[r] + tiny)).scalar_log10();
                let e = params.ild_step * (reference - decoded);
                let contra = if reference > 0.0 { r } else { l };
                gain_db[contra] = match params.ild_correction {
                    // Lower the quiet ear's target when the decoded ILD is too small.
                    IldCorrection::Target => (gain_db[contra] - e * reference.signum()).clamp(-24.0, 12.0),
                    // Weight it up by the size of the error, either direction.
                    IldCorrection::Weight => (gain_db[contra] + e.abs()).min(30.0),
                };
            }
        }
    }

    if let Some(settings) = params.imagls {
        let area = if hrirs.weights.is_none() {
            area_weights(hrirs.directions)
        } else {
            Vec::new()
        };
        let k0 = (1..bins)
            .find(|&k| k as f64 * hrirs.sample_rate / n_fft as f64 >= params.cutoff)
            .unwrap_or(bins);
        let bands: Vec<(usize, usize)> = ild_bands(params.cutoff, hrirs.sample_rate, n_fft, settings.bands_per_octave)
            .iter()
            .map(|&(a, b, _)| (a, b))
            .collect();
        let problem = Problem {
            y: &y,
            n: N,
            hre: &hre,
            him: &him,
            bins,
            k0,
            weights: hrirs.weights.unwrap_or(&area),
            bands: &bands,
            regularization: params.regularization,
        };
        refine::<V>(&problem, settings, &mut fr, &mut fi);
    }

    // Restore the delays, then back to time: unnormalized inverse, so divide by the
    // length.
    let fade = params.len / 4;
    for ear in 0..2 {
        for c in 0..N {
            let at = (ear * N + c) * bins;
            let (sr, si) = (&mut fr[at..][..bins], &mut fi[at..][..bins]);
            if delay[ear] > 0 {
                rotate(sr, si, -(delay[ear] as f64) / n_fft as f64);
            }
            fft.inverse(sr, si, &mut time);
            let dst = &mut out[(ear * N + c) * params.len..][..params.len];
            for t in 0..params.len {
                let mut w = 1.0 / n_fft as f64;
                if fade > 0 && t >= params.len - fade {
                    let u = (t - (params.len - fade)) as f64 / fade as f64;
                    w *= 0.5 * (1.0 + (core::f64::consts::PI * u).scalar_cos());
                }
                dst[t] = time[t] * w;
            }
        }
    }
    out
}

/// The decoder's output covariance `C = F^T G conj(F)` for ear coefficients `F` (`hr`,
/// `hi`: `[ear][channel]`) and a channel Gram matrix `G` (`n x n`, row-major, real).
fn decoder_covariance(gram: &[f64], hr: &[Vec<f64>; 2], hi: &[Vec<f64>; 2]) -> M2 {
    let n_ch = hr[0].len();
    let mut c = [[Cx::ZERO; 2]; 2];
    for n in 0..n_ch {
        for m in 0..n_ch {
            let g = gram[n * n_ch + m];
            if g == 0.0 {
                continue;
            }
            for i in 0..2 {
                for j in 0..2 {
                    c[i][j] = c[i][j].add(Cx(hr[i][n], hi[i][n]).mul(Cx(hr[j][m], -hi[j][m])).scale(g));
                }
            }
        }
    }
    c
}

/// Multiplies bin `k` of a spectrum by `e^{i 2 pi k shift}`: an advance of `shift`
/// times the transform length (negative: a delay).
fn rotate(re: &mut [f64], im: &mut [f64], shift: f64) {
    for k in 0..re.len() {
        let phi = 2.0 * core::f64::consts::PI * k as f64 * shift;
        let (s, c) = (phi.scalar_sin(), phi.scalar_cos());
        (re[k], im[k]) = (re[k] * c - im[k] * s, re[k] * s + im[k] * c);
    }
}

/// A complex number, for the 2 x 2 covariance algebra.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Cx(f64, f64);

impl Cx {
    const ZERO: Cx = Cx(0.0, 0.0);
    fn mul(self, o: Cx) -> Cx {
        Cx(self.0 * o.0 - self.1 * o.1, self.0 * o.1 + self.1 * o.0)
    }
    fn add(self, o: Cx) -> Cx {
        Cx(self.0 + o.0, self.1 + o.1)
    }
    fn conj(self) -> Cx {
        Cx(self.0, -self.1)
    }
    fn scale(self, s: f64) -> Cx {
        Cx(self.0 * s, self.1 * s)
    }
}

type M2 = [[Cx; 2]; 2];

fn m_mul(a: &M2, b: &M2) -> M2 {
    let mut c = [[Cx::ZERO; 2]; 2];
    for i in 0..2 {
        for j in 0..2 {
            c[i][j] = a[i][0].mul(b[0][j]).add(a[i][1].mul(b[1][j]));
        }
    }
    c
}

fn m_adjoint(a: &M2) -> M2 {
    [[a[0][0].conj(), a[1][0].conj()], [a[0][1].conj(), a[1][1].conj()]]
}

/// Square root of a 2 x 2 Hermitian positive semidefinite matrix, closed form:
/// `(A + sqrt(det A) I) / sqrt(tr A + 2 sqrt(det A))`.
fn m_sqrt_psd(a: &M2) -> M2 {
    let det = (a[0][0].0 * a[1][1].0 - (a[0][1].0 * a[0][1].0 + a[0][1].1 * a[0][1].1)).max(0.0);
    let s = det.scalar_sqrt();
    let t = (a[0][0].0 + a[1][1].0 + 2.0 * s).max(0.0).scalar_sqrt();
    if t == 0.0 {
        return [[Cx::ZERO; 2]; 2];
    }
    let inv = 1.0 / t;
    [
        [Cx(a[0][0].0 + s, 0.0).scale(inv), a[0][1].scale(inv)],
        [a[1][0].scale(inv), Cx(a[1][1].0 + s, 0.0).scale(inv)],
    ]
}

/// Inverse of a 2 x 2 complex matrix.
fn m_inverse(a: &M2) -> M2 {
    let det = a[0][0].mul(a[1][1]).add(a[0][1].mul(a[1][0]).scale(-1.0));
    let n = det.0 * det.0 + det.1 * det.1;
    let inv = Cx(det.0 / n, -det.1 / n);
    [
        [a[1][1].mul(inv), a[0][1].mul(inv).scale(-1.0)],
        [a[1][0].mul(inv).scale(-1.0), a[0][0].mul(inv)],
    ]
}

/// `A + eps tr(A) I` for a Hermitian `A`, keeping inverses finite.
fn m_regularized(a: &M2, eps: f64) -> M2 {
    let d = eps * (a[0][0].0 + a[1][1].0);
    [[Cx(a[0][0].0 + d, 0.0), a[0][1]], [a[1][0], Cx(a[1][1].0 + d, 0.0)]]
}

/// The diffuse-field covariance constraint at bin `k`. The diffuse field is the
/// `weights`-weighted average over the measured directions, for the HRIRs (`R = sum_d
/// w_d h_d h_d^H`, `h_d` the two ears' values) and for the decoder alike (`C = sum_d w_d
/// z_d z_d^H`, `z_d = F^T y_d`, i.e. `C = F^T G conj(F)` with the weighted Gram matrix `G =
/// sum_d w_d y_d y_d^T`), so both see the same incomplete grid. Each channel's ear pair
/// `f_n` becomes `M f_n` with `M = R^1/2 U C^-1/2`, making the output covariance exactly
/// `R`. The unitary `U` (the adjoint of the polar factor of `C^1/2 R^1/2`) keeps `M` as
/// close to the identity as the constraint allows (Vilkamo, Backstrom, Kuntz, "Optimized
/// covariance domain framework for time-frequency processing of spatial audio", JAES
/// 2013).
#[allow(clippy::too_many_arguments)]
fn covariance_constraint(
    hre: &[f64],
    him: &[f64],
    weights: &[f64],
    d_n: usize,
    bins: usize,
    k: usize,
    gram: &[f64],
    hr: &mut [Vec<f64>; 2],
    hi: &mut [Vec<f64>; 2],
) {
    let mut r = [[Cx::ZERO; 2]; 2];
    for d in 0..d_n {
        let h = [0, 1].map(|e| Cx(hre[(e * d_n + d) * bins + k], him[(e * d_n + d) * bins + k]));
        for i in 0..2 {
            for j in 0..2 {
                r[i][j] = r[i][j].add(h[i].mul(h[j].conj()).scale(weights[d]));
            }
        }
    }
    let c = decoder_covariance(gram, hr, hi);
    let n_ch = hr[0].len();
    // Keeps the inverses finite. The result's covariance is then `R` minus `eps tr(C) M
    // M^H`.
    let eps = 1e-12;
    let a = m_sqrt_psd(&m_regularized(&c, eps));
    let b = m_sqrt_psd(&r);
    let kab = m_mul(&a, &b);
    let p = m_sqrt_psd(&m_regularized(&m_mul(&m_adjoint(&kab), &kab), eps));
    let polar = m_mul(&kab, &m_inverse(&p));
    let m = m_mul(&m_mul(&b, &m_adjoint(&polar)), &m_inverse(&a));
    for n in 0..n_ch {
        let f = [Cx(hr[0][n], hi[0][n]), Cx(hr[1][n], hi[1][n])];
        for e in 0..2 {
            let g = m[e][0].mul(f[0]).add(m[e][1].mul(f[1]));
            (hr[e][n], hi[e][n]) = (g.0, g.1);
        }
    }
}

/// The MagLS objective (`sum_d (|Y H|_d - |h|_d)^2`) of channel coefficients `hr`, `hi`
/// against target magnitudes `mag`, for testing and diagnostics.
// RULE ZERO: f64 scalar code. `V` only reaches the dispatched `sh_matrix`.
pub fn magls_error<V, const L: usize, const N: usize>(
    directions: &[[f64; 3]],
    hr: &[f64],
    hi: &[f64],
    mag: &[f64],
) -> f64
where
    V: RealSpecialMath<Element = f64>,
{
    let y = sh_matrix::<V, L, N>(directions);
    let mut scratch = vec![0.0; 2 * directions.len()];
    magnitude_error(&y, N, hr, hi, mag, &mut scratch)
}

/// One bin's fit, exposed for tests: least squares of the complex target `(tr, ti)` when
/// `iterations == 0`, otherwise MagLS starting from the phases of `start` (`(hr, hi)`).
/// Returns the coefficients and the objective after each iteration.
#[allow(clippy::type_complexity)]
// RULE ZERO: f64 scalar code. `V` only reaches the dispatched `sh_matrix`.
pub fn fit_bin<V, const L: usize, const N: usize>(
    directions: &[[f64; 3]],
    tr: &[f64],
    ti: &[f64],
    start: (&[f64], &[f64]),
    iterations: usize,
    regularization: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>)
where
    V: RealSpecialMath<Element = f64>,
{
    let d_n = directions.len();
    let y = sh_matrix::<V, L, N>(directions);
    let mut g = vec![0.0; N * N];
    for row in y.as_chunks::<N>().0 {
        for i in 0..N {
            for j in 0..N {
                g[i * N + j] += row[i] * row[j];
            }
        }
    }
    let mean_diag = (0..N).map(|i| g[i * N + i]).sum::<f64>() / N as f64;
    for i in 0..N {
        g[i * N + i] += regularization * mean_diag;
    }
    let chol = cholesky(&g, N);
    let (mut hr, mut hi) = (start.0.to_vec(), start.1.to_vec());
    let mut errors = Vec::new();
    let mag: Vec<f64> = (0..d_n)
        .map(|d| (tr[d] * tr[d] + ti[d] * ti[d]).scalar_sqrt())
        .collect();
    let mut scratch = vec![0.0; 2 * d_n];
    if iterations == 0 {
        fit(&y, &chol, N, tr, ti, &mut hr, &mut hi);
        return (hr, hi, errors);
    }
    let (mut or, mut oi, mut t_r, mut t_i) = (vec![0.0; d_n], vec![0.0; d_n], vec![0.0; d_n], vec![0.0; d_n]);
    for _ in 0..iterations {
        reconstruct(&y, N, &hr, &hi, &mut or, &mut oi);
        for d in 0..d_n {
            let r = (or[d] * or[d] + oi[d] * oi[d]).scalar_sqrt();
            let (c, s) = if r > 0.0 { (or[d] / r, oi[d] / r) } else { (1.0, 0.0) };
            (t_r[d], t_i[d]) = (mag[d] * c, mag[d] * s);
        }
        fit(&y, &chol, N, &t_r, &t_i, &mut hr, &mut hi);
        errors.push(magnitude_error(&y, N, &hr, &hi, &mag, &mut scratch));
    }
    (hr, hi, errors)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic values in [-1, 1).
    fn noise(n: usize, seed: u64) -> Vec<f64> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 11) as f64 / (1u64 << 52) as f64 - 1.0
            })
            .collect()
    }

    /// The constraint's defining property: afterwards the decoder's output covariance
    /// `F^T G conj(F)` equals the target `R = sum_d w_d h_d h_d^H` (random complex ear
    /// values, filters, weights and a random positive definite Gram matrix), up to the
    /// regularization (`1e-12 tr(C) M M^H`, `M` near unit size here) and the rounding of
    /// 2 x 2 square roots and inverses: 1e-10 relative leaves margin for both.
    #[test]
    fn covariance_constraint_matches_target() {
        let (d_n, n, bins, k) = (40, 16, 3, 1);
        let hre = noise(2 * d_n * bins, 1);
        let him = noise(2 * d_n * bins, 2);
        let weights: Vec<f64> = noise(d_n, 3).iter().map(|v| 1.5 + v).collect();
        let y = noise(d_n * n, 4);
        let mut gram = vec![0.0; n * n];
        for (d, &w) in weights.iter().enumerate() {
            for i in 0..n {
                for j in 0..n {
                    gram[i * n + j] += w * y[d * n + i] * y[d * n + j];
                }
            }
        }
        let mut hr = [noise(n, 5), noise(n, 6)];
        let mut hi = [noise(n, 7), noise(n, 8)];
        covariance_constraint(&hre, &him, &weights, d_n, bins, k, &gram, &mut hr, &mut hi);
        let got = decoder_covariance(&gram, &hr, &hi);

        let mut want = [[Cx::ZERO; 2]; 2];
        for d in 0..d_n {
            let h = [0, 1].map(|e| Cx(hre[(e * d_n + d) * bins + k], him[(e * d_n + d) * bins + k]));
            for i in 0..2 {
                for j in 0..2 {
                    want[i][j] = want[i][j].add(h[i].mul(h[j].conj()).scale(weights[d]));
                }
            }
        }
        let scale = want[0][0].0 + want[1][1].0;
        for i in 0..2 {
            for j in 0..2 {
                let (g, w) = (got[i][j], want[i][j]);
                assert!(
                    (g.0 - w.0).abs() <= 1e-10 * scale && (g.1 - w.1).abs() <= 1e-10 * scale,
                    "({i},{j}): {g:?} vs {w:?}"
                );
            }
        }
    }
}
