//! HRIR sets: borrowed ([`Hrirs`]) and owned ([`HrirSet`]), from any source.

use alloc::vec;
use alloc::vec::Vec;

use thermite::prelude::*;

use thermite_dsp::conv::FftBackend;
use thermite_dsp::design::{minimum_phase, octave_smooth};
use thermite_dsp::resample::Resampler;

/// A measured HRIR set: `directions` (unit vectors, x front, y left, z up) and, per
/// direction, `taps` samples of the left and right ear responses (`left` and `right`
/// are `[direction][tap]`).
#[derive(Debug, Clone, Copy)]
pub struct Hrirs<'a> {
    /// Unit vectors toward each measured source.
    pub directions: &'a [[f64; 3]],
    /// Left-ear responses, `[direction][tap]`.
    pub left: &'a [f64],
    /// Right-ear responses, `[direction][tap]`.
    pub right: &'a [f64],
    /// Samples per response.
    pub taps: usize,
    /// Sample rate of the responses in Hz.
    pub sample_rate: f64,
    /// The area of the sphere each direction stands for (summing to 1), for diffuse-field
    /// quantities ([`MagLs::covariance`](super::MagLs::covariance)). `None` uses
    /// [`area_weights`].
    pub weights: Option<&'a [f64]>,
}

/// Approximate area weights for an irregular direction grid (summing to 1): each
/// direction's weight is the square of its mean angle to its 6 nearest neighbours.
/// Dense regions (near the horizon of ring grids) get less weight, sparse ones more.
///
/// # Panics
///
/// If there are fewer than 7 directions.
pub fn area_weights(directions: &[[f64; 3]]) -> Vec<f64> {
    assert!(directions.len() >= 7, "need at least 7 directions");
    let mut ang = vec![0.0; directions.len()];
    let mut w: Vec<f64> = directions
        .iter()
        .map(|a| {
            for (g, b) in ang.iter_mut().zip(directions) {
                *g = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]).clamp(-1.0, 1.0).scalar_acos();
            }
            ang.sort_by(f64::total_cmp);
            let m = ang[1..7].iter().sum::<f64>() / 6.0;
            m * m
        })
        .collect();
    let total: f64 = w.iter().sum();
    w.iter_mut().for_each(|v| *v /= total);
    w
}

/// An owned HRIR set, for sources that decode or compute their responses (an embedded
/// compressed set, a parametric head model) rather than lending arrays: the storage
/// behind an [`Hrirs`].
#[derive(Debug, Clone, PartialEq)]
pub struct HrirSet {
    /// Unit vectors toward each measured source (x front, y left, z up).
    pub directions: Vec<[f64; 3]>,
    /// `[direction][tap]`.
    pub left: Vec<f64>,
    /// `[direction][tap]`.
    pub right: Vec<f64>,
    /// Samples per response.
    pub taps: usize,
    /// Sample rate of the responses in Hz.
    pub sample_rate: f64,
}

impl HrirSet {
    /// A set from `(azimuth, elevation)` pairs in degrees (azimuth counterclockwise from
    /// the front, elevation up from the horizon: the SOFA spherical convention) and
    /// `[direction][tap]` responses per ear.
    ///
    /// # Panics
    ///
    /// If the responses are not `directions x taps`.
    pub fn from_spherical_degrees(
        angles: &[(f64, f64)],
        left: Vec<f64>,
        right: Vec<f64>,
        taps: usize,
        sample_rate: f64,
    ) -> Self {
        assert!(
            left.len() == angles.len() * taps && right.len() == angles.len() * taps,
            "responses must be directions x taps"
        );
        let rad = core::f64::consts::PI / 180.0;
        let directions = angles
            .iter()
            .map(|&(az, el)| {
                let (az, el) = (az * rad, el * rad);
                let ce = el.scalar_cos();
                [ce * az.scalar_cos(), ce * az.scalar_sin(), el.scalar_sin()]
            })
            .collect();
        Self {
            directions,
            left,
            right,
            taps,
            sample_rate,
        }
    }

    /// The set resampled to `rate` (unchanged if already at `rate`): each response as
    /// [`thermite_dsp::resample::resample`] gives it, one [`Resampler`] table for all,
    /// times `sample_rate / rate`. A filter's gain is the sum of its samples, so the scale
    /// keeps the loudness when the number of samples changes.
    pub fn resampled_to(&self, rate: f64) -> Self {
        if rate == self.sample_rate {
            return self.clone();
        }
        let r = Resampler::new(self.taps, self.sample_rate, rate, 32, 10.0);
        let taps = r.len_out();
        let gain = self.sample_rate / rate;
        let ear = |irs: &[f64]| -> Vec<f64> {
            let mut out = vec![0.0; irs.len() / self.taps * taps];
            for (ir, o) in irs.chunks_exact(self.taps).zip(out.chunks_exact_mut(taps)) {
                r.process(ir, o);
            }
            for o in &mut out {
                *o *= gain;
            }
            out
        };
        Self {
            directions: self.directions.clone(),
            left: ear(&self.left),
            right: ear(&self.right),
            taps,
            sample_rate: rate,
        }
    }

    /// The borrowed view [`magls`](super::magls) takes.
    #[inline(always)]
    pub fn as_hrirs(&self) -> Hrirs<'_> {
        Hrirs {
            directions: &self.directions,
            left: &self.left,
            right: &self.right,
            taps: self.taps,
            sample_rate: self.sample_rate,
            weights: None,
        }
    }

    /// Every response convolved with `filter` (both ears alike, so interaural
    /// differences are unchanged): `taps + filter.len() - 1` taps.
    pub fn filtered(&self, filter: &[f64]) -> Self {
        let taps = self.taps + filter.len() - 1;
        let ear = |irs: &[f64]| -> Vec<f64> {
            let mut out = vec![0.0; irs.len() / self.taps * taps];
            for (ir, o) in irs.chunks_exact(self.taps).zip(out.chunks_exact_mut(taps)) {
                for (i, &x) in ir.iter().enumerate() {
                    for (v, &h) in o[i..].iter_mut().zip(filter) {
                        *v += x * h;
                    }
                }
            }
            out
        };
        Self {
            directions: self.directions.clone(),
            left: ear(&self.left),
            right: ear(&self.right),
            taps,
            sample_rate: self.sample_rate,
        }
    }

    /// The set diffuse-field equalized by [`diffuse_field_filter`]: `taps +
    /// eq.filter_len - 1` taps.
    pub fn diffuse_field_equalized(&self, eq: &DiffuseFieldEq, fft: &mut impl FftBackend<f64>) -> Self {
        self.filtered(&diffuse_field_filter(&self.as_hrirs(), eq, fft))
    }
}

/// Diffuse-field equalization settings for [`diffuse_field_filter`].
///
/// A head's response averaged over all directions (the diffuse-field response) holds
/// what every direction shares: the ear canal entrance and pinna resonances, the
/// measurement chain. Directional cues are the deviations from it. Sets measured with a
/// dummy head and not equalized (MIT KEMAR, for one) carry that common colouring, so
/// they sound tonally shifted. Dividing it out leaves the directional cues and a flat
/// diffuse field (Moller, "Fundamentals of binaural technology", Applied Acoustics 36,
/// 1992; Larcher, Jot, Vandernoot, "Equalization methods in binaural technology", AES
/// Convention 1998).
#[derive(Debug, Clone, Copy)]
pub struct DiffuseFieldEq {
    /// Smoothing of the diffuse-field power in octaves (a third: the ear's critical
    /// bands at mid frequencies), so the filter follows the broad colouring, not every
    /// direction-averaged notch.
    pub smoothing: f64,
    /// Below this frequency (Hz) the correction holds its value here: measurement
    /// loudspeakers roll off at the bottom, and boosting that is not the head's response.
    pub low: f64,
    /// Above this frequency (Hz) the correction holds its value here, for the same reason
    /// at the top.
    pub high: f64,
    /// Largest boost or cut in dB.
    pub max_db: f64,
    /// Length of the minimum-phase equalizer in taps.
    pub filter_len: usize,
}

impl DiffuseFieldEq {
    /// Third-octave smoothing, corrected 100 Hz to 16 kHz, at most 20 dB either way,
    /// `filter_len` taps.
    #[inline(always)]
    pub fn new(filter_len: usize) -> Self {
        Self {
            smoothing: 1.0 / 3.0,
            low: 100.0,
            high: 16_000.0,
            max_db: 20.0,
            filter_len,
        }
    }
}

/// The diffuse-field power response of `hrirs` per bin (`fft.len() / 2 + 1` bins): the
/// area-weighted mean over directions of both ears' `|H|^2` ([`Hrirs::weights`], else
/// [`area_weights`]).
///
/// # Panics
///
/// If the HRIR arrays are not `directions x taps` or the FFT is shorter than the taps.
pub fn diffuse_field_power(hrirs: &Hrirs<'_>, fft: &mut impl FftBackend<f64>) -> Vec<f64> {
    let (d_n, taps, n_fft) = (hrirs.directions.len(), hrirs.taps, fft.len());
    assert!(
        hrirs.left.len() == d_n * taps && hrirs.right.len() == d_n * taps,
        "HRIRs must be directions x taps"
    );
    assert!(n_fft >= taps, "FFT too short");
    let bins = n_fft / 2 + 1;
    let computed = if hrirs.weights.is_none() {
        area_weights(hrirs.directions)
    } else {
        Vec::new()
    };
    let weights = hrirs.weights.unwrap_or(&computed);
    let mut time = vec![0.0; n_fft];
    let (mut re, mut im) = (vec![0.0; bins], vec![0.0; bins]);
    let mut power = vec![0.0; bins];
    for irs in [hrirs.left, hrirs.right] {
        for (ir, &w) in irs.chunks_exact(taps).zip(weights) {
            time[..taps].copy_from_slice(ir);
            fft.forward(&time, &mut re, &mut im);
            for k in 0..bins {
                power[k] += 0.5 * w * (re[k] * re[k] + im[k] * im[k]);
            }
        }
    }
    power
}

/// The minimum-phase filter (`eq.filter_len` taps) that flattens the diffuse-field
/// response of `hrirs` ([`diffuse_field_power`], smoothed by `eq.smoothing` octaves) to
/// 0 dB between `eq.low` and `eq.high`, held at its edge values outside and limited to
/// `eq.max_db`. One filter for both ears, so interaural level and time differences are
/// untouched. Truncated to `eq.filter_len` with a half Hann fade over the last quarter.
/// An FFT of four or more times the longer of the taps and the filter keeps the
/// cepstral design accurate.
///
/// # Panics
///
/// As [`diffuse_field_power`], or if the FFT is shorter than the filter.
pub fn diffuse_field_filter(hrirs: &Hrirs<'_>, eq: &DiffuseFieldEq, fft: &mut impl FftBackend<f64>) -> Vec<f64> {
    let n_fft = fft.len();
    assert!(n_fft >= eq.filter_len, "FFT too short");
    let smooth = octave_smooth(&diffuse_field_power(hrirs, fft), eq.smoothing);
    let bins = smooth.len();
    let hz = hrirs.sample_rate / n_fft as f64;
    let edge = |f: f64| ((f / hz).round() as usize).clamp(1, bins - 1);
    let (lo, hi) = (edge(eq.low), edge(eq.high).max(edge(eq.low)));
    // ln of the inverse magnitude, `-ln(P) / 2`, clamped and held outside lo...hi.
    let limit = eq.max_db * core::f64::consts::LN_10 / 20.0;
    let mut log_mag: Vec<f64> = smooth
        .iter()
        .map(|&p| (-0.5 * p.max(1e-300).scalar_ln()).clamp(-limit, limit))
        .collect();
    let (at_lo, at_hi) = (log_mag[lo], log_mag[hi]);
    log_mag[..lo].fill(at_lo);
    log_mag[hi + 1..].fill(at_hi);
    let mut full = vec![0.0; n_fft];
    minimum_phase(fft, &log_mag, &mut full);
    let len = eq.filter_len;
    let fade = len / 4;
    let mut out = full[..len].to_vec();
    for (t, v) in out.iter_mut().enumerate().skip(len - fade) {
        let u = (t - (len - fade)) as f64 / fade as f64;
        *v *= 0.5 * (1.0 + (core::f64::consts::PI * u).scalar_cos());
    }
    out
}
