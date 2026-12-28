//! Direct per-source binaural rendering: each source gets its own interpolated HRIR
//! instead of passing through the ambisonic bus.
//!
//! An order-3 bus cannot hold the interaural time difference (ITD) above about 1.5 kHz,
//! and blurs it below (about 140 us mean error on SADIE II at order 3, against a just
//! noticeable difference near 20 us). Rendering the nearest or most important sources
//! directly fixes that for them: every HRIR is split into a minimum-phase filter and a
//! pure onset delay per ear (HRIRs are close to minimum phase plus delay: Kulkarni,
//! Isabelle, Colburn, "Sensitivity of human subjects to head-related transfer-function
//! phase spectra", JASA 1999), filters and delays are interpolated separately between
//! measured directions, and each ear plays its filter after a fractional delay. The
//! ITD is then the measured one, and moves smoothly.
//!
//! Hybrid rendering: send a source either here or into the bus encoder, not both. Its
//! reverb send still goes to the bus.
//!
//! - [`DirectHrtf`]: the preprocessed set (init time, `f64`), with [`DirectHrtf::lookup`]
//!   for any direction.
//! - [`DirectGrid`]: the set resampled onto rings of constant elevation
//!   ([`DirectHrtf::grid`], the default: the set's own measurement rings when it has them,
//!   [`DirectHrtf::gridded_on_rings`], [`DirectHrtf::gridded_rows`]) or an equal-area
//!   octahedral map ([`DirectHrtf::gridded`]) for constant-time
//!   lookups from the audio thread.
//! - [`DirectBank`]: renders `V::LANES` sources at once, one per lane, crossfading to new
//!   filters and ramping delays across each block. Near-field shelves
//!   ([`near`](super::near)) attach per lane.

use alloc::vec;
use alloc::vec::Vec;

use num_traits::NumCast;
use thermite::element::FloatElement;
use thermite::math::ScalarMath;
use thermite::prelude::*;

use super::binaural::Hrirs;
use super::near::Shelf;
use thermite_dsp::conv::FftBackend;
use thermite_dsp::delay::LaneRing;
use thermite_dsp::design::minimum_phase_spectrum;
use thermite_dsp::math::flush;
use crate::policy::DefaultAudioPolicy;

/// Onset delays are measured below this frequency (Hz), where interaural time
/// differences are heard.
const ONSET_CUTOFF: f64 = 3000.0;

/// A HRIR set as minimum-phase filters plus per-ear onset delays.
#[derive(Debug, Clone)]
pub struct DirectHrtf {
    /// Unit vectors toward each measured source (x front, y left, z up).
    pub directions: Vec<[f64; 3]>,
    /// `[direction][ear][tap]` minimum-phase responses, `len` taps each.
    pub filters: Vec<f64>,
    /// `[direction][ear]` onset delays in samples.
    pub delays: Vec<[f64; 2]>,
    /// Taps per filter.
    pub len: usize,
    /// Sample rate of the filters and delays in Hz.
    pub sample_rate: f64,
}

/// The minimum-phase version of the response whose spectrum is `(re, im)`, by the real
/// cepstrum (fold the cepstrum of `ln |H|` onto positive quefrencies, exponentiate),
/// into `out` (`fft.len()` samples). The magnitude is floored 100 dB below its peak.
#[allow(clippy::too_many_arguments)]
fn minimum_phase(
    fft: &mut impl FftBackend<f64>,
    re: &[f64],
    im: &[f64],
    log: &mut [f64],
    zero: &[f64],
    ceps: &mut [f64],
    sr: &mut [f64],
    si: &mut [f64],
    out: &mut [f64],
) {
    let n = fft.len();
    let mut peak = 0.0f64;
    for k in 0..re.len() {
        peak = peak.max(re[k] * re[k] + im[k] * im[k]);
    }
    let floor = peak * 1e-10;
    for k in 0..re.len() {
        log[k] = 0.5 * (re[k] * re[k] + im[k] * im[k]).max(floor).scalar_ln();
    }
    minimum_phase_spectrum(fft, log, zero, ceps, sr, si);
    fft.inverse(sr, si, out);
    let scale = 1.0 / n as f64;
    for v in out.iter_mut() {
        *v *= scale;
    }
}

/// Lag (samples, fractional) of the largest value of `xc` within `0..max`, refined by a
/// parabola through the peak and its neighbours.
#[thermite::no_panic]
fn peak_lag(xc: &[f64], max: usize) -> f64 {
    let n = xc.len();
    let mut best = 0;
    for lag in 1..max.min(n / 2) {
        if xc[lag] > xc[best] {
            best = lag;
        }
    }
    let (y0, y1, y2) = (xc[(best + n - 1) % n], xc[best], xc[best + 1]);
    let den = y0 - 2.0 * y1 + y2;
    let frac = if den != 0.0 { 0.5 * (y0 - y2) / den } else { 0.0 };
    best as f64 + frac.clamp(-0.5, 0.5)
}

/// Solves `[a b c] w = d` (columns `a`, `b`, `c`) by Cramer's rule, `None` if singular.
#[thermite::no_panic]
fn solve3(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> Option<[f64; 3]> {
    let det3 = |a: [f64; 3], b: [f64; 3], c: [f64; 3]| {
        a[0] * (b[1] * c[2] - b[2] * c[1]) - b[0] * (a[1] * c[2] - a[2] * c[1]) + c[0] * (a[1] * b[2] - a[2] * b[1])
    };
    let det = det3(a, b, c);
    if det.abs() < 1e-12 {
        return None;
    }
    Some([det3(d, b, c) / det, det3(a, d, c) / det, det3(a, b, d) / det])
}

#[thermite::no_panic_all]
impl DirectHrtf {
    /// Splits every response of `hrirs` into a minimum-phase filter of `len` taps (faded
    /// out over its last quarter with a half Hann window) and an onset delay per ear:
    /// the lag of the peak of the cross-correlation between the response and its
    /// minimum-phase version (the excess-phase delay, Nam, Kolar, Abel, "On the
    /// minimum-phase nature of head-related transfer functions", AES 2008).
    ///
    /// `fft` sets the cepstrum's resolution: its length must be at least `2 taps` and
    /// `len`. 8 times the HRIR length or more keeps cepstral aliasing negligible.
    ///
    /// # Panics
    ///
    /// If the HRIR arrays are not `directions x taps` or the FFT is too short.
    #[may_panic]
    pub fn new(hrirs: &Hrirs<'_>, len: usize, fft: &mut impl FftBackend<f64>) -> Self {
        let (d_n, taps, n) = (hrirs.directions.len(), hrirs.taps, fft.len());
        assert!(
            hrirs.left.len() == d_n * taps && hrirs.right.len() == d_n * taps,
            "HRIRs must be directions x taps"
        );
        assert!(n.is_multiple_of(2) && n >= 2 * taps && n >= len, "FFT too short");
        let bins = n / 2 + 1;
        let mut time = vec![0.0; n];
        let (mut re, mut im) = (vec![0.0; bins], vec![0.0; bins]);
        let (mut log, zero) = (vec![0.0; bins], vec![0.0; bins]);
        let (mut sr, mut si) = (vec![0.0; bins], vec![0.0; bins]);
        let (mut ceps, mut min) = (vec![0.0; n], vec![0.0; n]);
        let mut filters = vec![0.0; d_n * 2 * len];
        let mut delays = vec![[0.0; 2]; d_n];
        let fade = len / 4;
        let cut = ((ONSET_CUTOFF * n as f64 / hrirs.sample_rate) as usize).clamp(2, bins);
        for d in 0..d_n {
            for (ear, irs) in [hrirs.left, hrirs.right].into_iter().enumerate() {
                time.fill(0.0);
                time[..taps].copy_from_slice(&irs[d * taps..][..taps]);
                fft.forward(&time, &mut re, &mut im);
                minimum_phase(fft, &re, &im, &mut log, &zero, &mut ceps, &mut sr, &mut si, &mut min);
                // Cross-correlation `h * conj(h_min)` below `cut`. `sr`, `si` still hold
                // `H_min`.
                for k in 0..bins {
                    let (a, b) = if k < cut {
                        (re[k] * sr[k] + im[k] * si[k], im[k] * sr[k] - re[k] * si[k])
                    } else {
                        (0.0, 0.0)
                    };
                    (log[k], ceps[k]) = (a, b);
                }
                fft.inverse(&log, &ceps[..bins], &mut time);
                delays[d][ear] = peak_lag(&time, taps);
                let dst = &mut filters[(d * 2 + ear) * len..][..len];
                for t in 0..len {
                    let mut w = 1.0;
                    if fade > 0 && t >= len - fade {
                        let u = (t - (len - fade)) as f64 / fade as f64;
                        w = 0.5 * (1.0 + (core::f64::consts::PI * u).scalar_cos());
                    }
                    dst[t] = min[t] * w;
                }
            }
        }
        Self {
            directions: hrirs.directions.to_vec(),
            filters,
            delays,
            len,
            sample_rate: hrirs.sample_rate,
        }
    }

    /// The longest onset delay in the set, in samples.
    pub fn max_delay(&self) -> f64 {
        self.delays.iter().flatten().fold(0.0f64, |m, &v| m.max(v))
    }

    /// Interpolated filters (into `left`, `right`, `len` taps each) and onset delays for
    /// unit direction `dir`: barycentric weights over the smallest triangle of measured
    /// directions (among the 8 nearest) that contains `dir`, or inverse-angle weights of
    /// the 3 nearest when none does.
    ///
    /// # Panics
    ///
    /// If `left` or `right` is not `len` long, or the set has fewer than 3 directions.
    #[may_panic]
    pub fn lookup(&self, dir: [f64; 3], left: &mut [f64], right: &mut [f64]) -> [f64; 2] {
        let (idx, w) = self.weights(dir);
        let len = self.len;
        assert!(left.len() == len && right.len() == len, "filters must be len taps");
        left.fill(0.0);
        right.fill(0.0);
        let mut delay = [0.0; 2];
        for (&d, &w) in idx.iter().zip(&w) {
            let f = &self.filters[d * 2 * len..][..2 * len];
            for t in 0..len {
                left[t] += w * f[t];
                right[t] += w * f[len + t];
            }
            delay[0] += w * self.delays[d][0];
            delay[1] += w * self.delays[d][1];
        }
        delay
    }

    /// Up to 3 directions and weights (summing to 1) for `dir`.
    #[may_panic]
    fn weights(&self, dir: [f64; 3]) -> ([usize; 3], [f64; 3]) {
        const K: usize = 8;
        assert!(self.directions.len() >= 3, "need at least 3 directions");
        // The K nearest by dot product, best first.
        let mut near = [(f64::NEG_INFINITY, 0usize); K];
        for (d, v) in self.directions.iter().enumerate() {
            let dot = v[0] * dir[0] + v[1] * dir[1] + v[2] * dir[2];
            if dot > near[K - 1].0 {
                let mut j = K - 1;
                while j > 0 && near[j - 1].0 < dot {
                    near[j] = near[j - 1];
                    j -= 1;
                }
                near[j] = (dot, d);
            }
        }
        let k = K.min(self.directions.len());
        if near[0].0 > 1.0 - 1e-12 {
            return ([near[0].1, near[0].1, near[0].1], [1.0, 0.0, 0.0]);
        }
        let mut best: Option<(f64, [usize; 3], [f64; 3])> = None;
        for a in 0..k {
            for b in a + 1..k {
                for c in b + 1..k {
                    let ids = [near[a].1, near[b].1, near[c].1];
                    let [p, q, r] = ids.map(|i| self.directions[i]);
                    let Some(w) = solve3(p, q, r, dir) else { continue };
                    let sum = w[0] + w[1] + w[2];
                    if sum <= 0.0 || w.iter().any(|&v| v < -1e-9 * sum) {
                        continue;
                    }
                    // Smallest triangle: largest sum of pairwise dot products.
                    let size = -(p[0] * q[0] + p[1] * q[1] + p[2] * q[2])
                        - (q[0] * r[0] + q[1] * r[1] + q[2] * r[2])
                        - (p[0] * r[0] + p[1] * r[1] + p[2] * r[2]);
                    if best.is_none_or(|b| size < b.0) {
                        best = Some((size, ids, w.map(|v| v.max(0.0) / sum)));
                    }
                }
            }
        }
        if let Some((_, ids, w)) = best {
            return (ids, w);
        }
        let ids = [near[0].1, near[1].1, near[2].1];
        let mut w = [0.0; 3];
        for j in 0..3 {
            w[j] = 1.0 / near[j].0.clamp(-1.0, 1.0).scalar_acos().max(1e-9);
        }
        let s = w[0] + w[1] + w[2];
        (ids, w.map(|v| v / s))
    }
}

/// Samples `i` and `i + 1` of a ring of `count` (at least 1), `i >= count` meaning sample
/// 0. Both are below `count`.
#[inline(always)]
#[thermite::no_panic]
fn ring_pair(i: usize, count: usize) -> (usize, usize) {
    let first = if i < count { i } else { 0 };
    // `first < count`, so the sum is at most `count`.
    let next = if first + 1 < count { first + 1 } else { 0 };
    (first, next)
}

/// `|x|`.
#[inline(always)]
#[thermite::no_panic]
fn abs<E: FloatElement>(x: E) -> E {
    if x < E::ZERO { -x } else { x }
}

/// `max(x, 0)`.
#[inline(always)]
#[thermite::no_panic]
fn nonnegative<E: FloatElement>(x: E) -> E {
    if x < E::ZERO { E::ZERO } else { x }
}

/// `|x|` with the sign of `s`.
#[inline(always)]
#[thermite::no_panic]
fn with_sign<E: FloatElement>(x: E, s: E) -> E {
    if s < E::ZERO { -abs(x) } else { abs(x) }
}

/// Clarberg's equal-area map from the unit square to the unit sphere ("Fast equal-area
/// mapping of the (hemi)sphere using SIMD", JGT 2008), the same map as pbrt-v4's
/// `EqualAreaSquareToSphere`: the square folds onto an octahedron, the inner diamond
/// (`|u'| + |v'| <= 1` in `[-1, 1]` coordinates) is the `z >= 0` hemisphere and the
/// corners the `z < 0` one. Equal areas of the square map to equal areas of the sphere.
///
/// `(u, v)` in `[0, 1]^2`, returning a unit vector (x, y, z in this crate's frame).
#[thermite::no_panic]
pub fn equal_area_square_to_sphere<E: FloatElement + ScalarMath>(u: E, v: E) -> [E; 3] {
    let two = const { E::ConstInt::<2>::VALUE };
    let (u, v) = (two * u - E::ONE, two * v - E::ONE);
    let (up, vp) = (abs(u), abs(v));
    let signed = E::ONE - (up + vp);
    let r = E::ONE - abs(signed);
    let phi = if r == E::ZERO { E::ONE } else { (vp - up) / r + E::ONE } * E::FRAC_PI_4;
    let z = with_sign(E::ONE - r * r, signed);
    let (s, c) = phi.scalar_sin_cos();
    let scale = r * <E as FloatElement>::sqrt(nonnegative(two - r * r));
    [with_sign(c, u) * scale, with_sign(s, v) * scale, z]
}

/// The inverse of [`equal_area_square_to_sphere`] (pbrt-v4's `EqualAreaSphereToSquare`,
/// with an exact `atan` in place of its polynomial): unit vector to `(u, v)` in
/// `[0, 1]^2`.
#[thermite::no_panic]
pub fn equal_area_sphere_to_square<E: FloatElement + ScalarMath>(d: [E; 3]) -> (E, E) {
    let (x, y, z) = (abs(d[0]), abs(d[1]), abs(d[2]));
    let r = <E as FloatElement>::sqrt(nonnegative(E::ONE - z));
    let (a, b) = if x > y { (x, y) } else { (y, x) };
    let b = if a == E::ZERO { E::ZERO } else { b / a };
    let mut phi = b.scalar_atan() * E::FRAC_2_PI;
    if x < y {
        phi = E::ONE - phi;
    }
    let mut v = phi * r;
    let mut u = r - v;
    if d[2] < E::ZERO {
        (u, v) = (E::ONE - v, E::ONE - u);
    }
    let half = E::FRAC_1_2;
    (
        half * (with_sign(u, d[0]) + E::ONE),
        half * (with_sign(v, d[1]) + E::ONE),
    )
}

/// The equal-area octahedral map with extra resolution at the horizon: the height `z`
/// is warped to `z' = sin(a z) / sin(a)` before [`equal_area_square_to_sphere`]'s
/// inverse, so sample density on the sphere is proportional to `g'(z) = a cos(a z) /
/// sin(a)`: highest at ear height, and `1 / cos(a)` times the poles' there (`ratio`).
/// Azimuth is untouched. `ratio = 1` is the plain equal-area map.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HorizonWarp<E> {
    a: E,
    sin_a: E,
}

#[thermite::no_panic_all]
impl<E: FloatElement + ScalarMath> HorizonWarp<E> {
    /// A warp with `ratio` times the poles' sample density at the horizon.
    ///
    /// # Panics
    ///
    /// If `ratio < 1`.
    #[may_panic]
    pub fn new(ratio: E) -> Self {
        assert!(ratio >= E::ONE, "ratio must be at least 1");
        let a = (E::ONE / ratio).scalar_acos();
        Self {
            a,
            sin_a: a.scalar_sin(),
        }
    }

    /// `[x, y]` scaled by `sqrt(1 - z_to^2) / sqrt(1 - z_from^2)`: the same azimuth at
    /// another height.
    #[inline(always)]
    fn rescale(d: [E; 3], z_to: E) -> [E; 3] {
        let from = E::ONE - d[2] * d[2];
        let to = nonnegative(E::ONE - z_to * z_to);
        let s = if from > E::ZERO {
            <E as FloatElement>::sqrt(to / from)
        } else {
            E::ZERO
        };
        [d[0] * s, d[1] * s, z_to]
    }

    /// Square `(u, v)` in `[0, 1]^2` to a unit vector.
    pub fn square_to_sphere(&self, u: E, v: E) -> [E; 3] {
        let p = equal_area_square_to_sphere(u, v);
        if self.a == E::ZERO {
            return p;
        }
        let z = (p[2] * self.sin_a).scalar_asin() / self.a;
        Self::rescale(p, z)
    }

    /// Unit vector to square `(u, v)` in `[0, 1]^2`.
    pub fn sphere_to_square(&self, d: [E; 3]) -> (E, E) {
        if self.a == E::ZERO {
            return equal_area_sphere_to_square(d);
        }
        let z = (self.a * d[2]).scalar_sin() / self.sin_a;
        equal_area_sphere_to_square(Self::rescale(d, z))
    }
}

/// One row of a ring layout ([`DirectHrtf::gridded_rows`]): `count` samples evenly
/// spaced in azimuth at one elevation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GridRow {
    /// Elevation in degrees, up from the horizon (`-90..=90`).
    pub elevation: f64,
    /// Samples in the row (1 at a pole).
    pub count: usize,
    /// Azimuth of the first sample in degrees, counterclockwise from the front.
    pub azimuth: f64,
}

/// Rows of a latitude / longitude layout with `step_degrees` between rows (adjusted to
/// divide 180) and azimuth counts thinned by `cos(elevation)`, so samples are about
/// `step` apart on every row: `max(1, round(360 cos(el) / step))` per row, one at each
/// pole.
///
/// # Panics
///
/// If `step_degrees` is not in `(0, 90]`.
pub fn thinned_rows(step_degrees: f64) -> Vec<GridRow> {
    assert!(
        step_degrees > 0.0 && step_degrees <= 90.0,
        "step must be in (0, 90] degrees"
    );
    let rows = (180.0 / step_degrees).round().max(1.0) as usize;
    let step = 180.0 / rows as f64;
    (0..=rows)
        .map(|k| {
            let elevation = -90.0 + k as f64 * step;
            let c = (elevation * core::f64::consts::PI / 180.0).scalar_cos();
            let count = if k == 0 || k == rows {
                1
            } else {
                (360.0 * c / step).round().max(1.0) as usize
            };
            GridRow {
                elevation,
                count,
                azimuth: 0.0,
            }
        })
        .collect()
}

/// Where a [`DirectGrid`]'s samples sit.
#[derive(Debug, Clone)]
enum Layout {
    /// `n x n` octahedral map, sample `j n + i`.
    Octahedral { n: usize, warp: HorizonWarp<f32> },
    /// Rows by ascending elevation (radians), from pole to pole. Row `r` holds `count[r]`
    /// samples from index `start[r]`, the first at azimuth `azimuth[r]` (radians).
    Rings {
        elevation: Vec<f32>,
        count: Vec<usize>,
        start: Vec<usize>,
        azimuth: Vec<f32>,
    },
}

/// A [`DirectHrtf`] resampled once onto a fixed layout, so a lookup finds four samples
/// by arithmetic and blends them bilinearly: no search. Engines with fast HRTF paths also use grid-based lookup (the
/// 3D Tune-In Toolkit resamples every set to a 5 degree grid offline). Two layouts:
///
/// - Octahedral ([`DirectHrtf::gridded`]): an `n x n` equal-area octahedral map (or
///   [`HorizonWarp`]ed toward ear height). The direction maps to the square and the four
///   nearest cells blend. Unwarped, every sample stands for the same solid angle (`4 pi /
///   n^2`). The layout is the environment-map one, with no crowded rows near the poles.
///   Samples sit at cell centres, `((i + 1/2) / n, (j + 1/2) / n)`. Across the square's
///   edges the map continues mirrored (pbrt-v4's `WrapEqualAreaSquare`), and mirroring a
///   cell centre lands on another cell centre, so seams are plain index arithmetic.
/// - Rings ([`DirectHrtf::gridded_rows`], [`DirectHrtf::gridded_on_rings`]): rows of
///   constant elevation, each with its own azimuth count, from pole to pole. The two rows
///   around the elevation blend, each between its two samples around the azimuth. On a
///   set measured on rings (SADIE II, MIT KEMAR) with the set's own rows, every sample is
///   a measured response, so a lookup interpolates once instead of twice.
///
/// Each sample holds [`DirectHrtf::lookup`]'s result there, stored in `f32` (the audio
/// thread's type).
#[derive(Debug, Clone)]
pub struct DirectGrid {
    layout: Layout,
    /// `[sample][ear][tap]`.
    filters: Vec<f32>,
    /// `[sample][ear]` onset delays in samples.
    delays: Vec<[f32; 2]>,
    /// Taps per filter.
    pub len: usize,
    /// Sample rate of the filters and delays in Hz.
    pub sample_rate: f64,
    max_delay: f64,
}

#[thermite::no_panic_all]
impl DirectHrtf {
    /// This set on an octahedral map with `n = round(sqrt(4 pi) / step)` cells per side
    /// (see [`DirectGrid`]): unwarped, each covers a `step x step` solid angle. `ratio`
    /// ([`HorizonWarp`]) moves samples toward ear height, `ratio` times denser there than
    /// at the poles (1 = equal area). Memory: `n^2` samples of `2 len + 2` `f32`s. 5
    /// degrees (`n = 41`) at 64 taps is about 0.87 MB.
    ///
    /// For a set measured on rings, [`gridded_on_rings`](Self::gridded_on_rings) is more
    /// accurate at ear height for the same memory: this map's samples fall between the
    /// measured rings, so each lookup interpolates measurements twice.
    ///
    /// # Panics
    ///
    /// If `step_degrees` is not in `(0, 90]` or `ratio < 1`.
    #[may_panic]
    pub fn gridded(&self, step_degrees: f64, ratio: f64) -> DirectGrid {
        assert!(
            step_degrees > 0.0 && step_degrees <= 90.0,
            "step must be in (0, 90] degrees"
        );
        let warp = HorizonWarp::new(ratio);
        let step = step_degrees * core::f64::consts::PI / 180.0;
        let n = ((4.0 * core::f64::consts::PI).scalar_sqrt() / step).round().max(2.0) as usize;
        let len = self.len;
        let mut filters = vec![0.0f32; n * n * 2 * len];
        let mut delays = vec![[0.0f32; 2]; n * n];
        let (mut l, mut r) = (vec![0.0; len], vec![0.0; len]);
        for j in 0..n {
            for i in 0..n {
                let (u, v) = ((i as f64 + 0.5) / n as f64, (j as f64 + 0.5) / n as f64);
                let p = j * n + i;
                let tau = self.lookup(warp.square_to_sphere(u, v), &mut l, &mut r);
                delays[p] = tau.map(|t| t as f32);
                let dst = &mut filters[p * 2 * len..][..2 * len];
                for (o, v) in dst.iter_mut().zip(l.iter().chain(&r)) {
                    *o = *v as f32;
                }
            }
        }
        let warp = HorizonWarp::new(ratio as f32);
        DirectGrid {
            layout: Layout::Octahedral { n, warp },
            filters,
            delays,
            len,
            sample_rate: self.sample_rate,
            max_delay: self.max_delay(),
        }
    }

    /// The set's measurement rows, if it was measured on rings: directions grouped by
    /// elevation (consecutive elevations within `tolerance_degrees` form one row), each row
    /// evenly spaced in azimuth within the tolerance and at least 3 long. Directions within
    /// the tolerance of a pole form a one-sample row. `None` for a scattered set (any row
    /// that fails those tests, e.g. a spiral's one direction per elevation).
    #[may_panic]
    pub fn measured_rows(&self, tolerance_degrees: f64) -> Option<Vec<GridRow>> {
        let deg = 180.0 / core::f64::consts::PI;
        let tol = tolerance_degrees;
        let mut pts: Vec<(f64, f64)> = self
            .directions
            .iter()
            .map(|d| {
                (
                    d[2].clamp(-1.0, 1.0).scalar_asin() * deg,
                    (d[1].scalar_atan2(d[0]) * deg).rem_euclid(360.0),
                )
            })
            .collect();
        pts.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut rows = Vec::new();
        let mut i = 0;
        while i < pts.len() {
            let mut j = i + 1;
            while j < pts.len() && pts[j].0 - pts[j - 1].0 <= tol {
                j += 1;
            }
            let ring = &mut pts[i..j];
            let elevation = ring.iter().map(|p| p.0).sum::<f64>() / ring.len() as f64;
            if elevation.abs() >= 90.0 - tol {
                rows.push(GridRow {
                    elevation: 90f64.copysign(elevation),
                    count: 1,
                    azimuth: 0.0,
                });
            } else {
                ring.sort_by(|a, b| a.1.total_cmp(&b.1));
                let (count, az0) = (ring.len(), ring[0].1);
                if count < 3 {
                    return None;
                }
                let step = 360.0 / count as f64;
                for (k, p) in ring.iter().enumerate() {
                    if (p.1 - az0 - k as f64 * step).abs() > tol {
                        return None;
                    }
                }
                rows.push(GridRow {
                    elevation,
                    count,
                    azimuth: az0,
                });
            }
            i = j;
        }
        Some(rows)
    }

    /// This set on a ring layout (see [`DirectGrid`]): one row per entry of `rows` (any
    /// order), plus a one-sample row at each pole the rows do not reach. Memory: one
    /// sample of `2 len + 2` `f32`s per row entry.
    ///
    /// # Panics
    ///
    /// If `rows` is empty, a row has no samples, an elevation is outside `-90..=90`, or two
    /// rows share an elevation.
    #[may_panic]
    pub fn gridded_rows(&self, rows: &[GridRow]) -> DirectGrid {
        assert!(!rows.is_empty(), "need at least one row");
        let mut rows = rows.to_vec();
        rows.sort_by(|a, b| a.elevation.total_cmp(&b.elevation));
        for (k, r) in rows.iter().enumerate() {
            assert!(
                r.count > 0 && (-90.0..=90.0).contains(&r.elevation),
                "rows need samples and elevations in -90..=90"
            );
            assert!(
                k == 0 || r.elevation > rows[k - 1].elevation,
                "row elevations must differ"
            );
        }
        if rows[0].elevation > -90.0 {
            rows.insert(
                0,
                GridRow {
                    elevation: -90.0,
                    count: 1,
                    azimuth: 0.0,
                },
            );
        }
        if rows[rows.len() - 1].elevation < 90.0 {
            rows.push(GridRow {
                elevation: 90.0,
                count: 1,
                azimuth: 0.0,
            });
        }
        let rad = core::f64::consts::PI / 180.0;
        let total: usize = rows.iter().map(|r| r.count).sum();
        let len = self.len;
        let mut filters = vec![0.0f32; total * 2 * len];
        let mut delays = vec![[0.0f32; 2]; total];
        let (mut l, mut r) = (vec![0.0; len], vec![0.0; len]);
        let (mut elevation, mut count, mut start, mut azimuth) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut p = 0;
        for row in &rows {
            let (se, ce) = (row.elevation * rad).scalar_sin_cos();
            elevation.push((row.elevation * rad) as f32);
            count.push(row.count);
            start.push(p);
            azimuth.push((row.azimuth * rad) as f32);
            for k in 0..row.count {
                let (sa, ca) = ((row.azimuth + k as f64 * 360.0 / row.count as f64) * rad).scalar_sin_cos();
                let tau = self.lookup([ce * ca, ce * sa, se], &mut l, &mut r);
                delays[p] = tau.map(|t| t as f32);
                let dst = &mut filters[p * 2 * len..][..2 * len];
                for (o, v) in dst.iter_mut().zip(l.iter().chain(&r)) {
                    *o = *v as f32;
                }
                p += 1;
            }
        }
        DirectGrid {
            layout: Layout::Rings {
                elevation,
                count,
                start,
                azimuth,
            },
            filters,
            delays,
            len,
            sample_rate: self.sample_rate,
            max_delay: self.max_delay(),
        }
    }

    /// The default lookup grid: [`gridded_on_rings`](Self::gridded_on_rings) at 5 degrees.
    /// On a ring-measured set every sample is a measured response, which gives the lowest
    /// error at ear height for the least memory. A scattered set falls back to the 5
    /// degree octahedral map.
    #[inline(always)]
    pub fn grid(&self) -> DirectGrid {
        self.gridded_on_rings(5.0)
    }

    /// On the set's own measurement rows when it has them ([`measured_rows`](Self::measured_rows)
    /// within 0.01 degrees: SADIE II, MIT KEMAR), so every sample is a measured response.
    /// Otherwise the equal-area octahedral map at `step_degrees` (`gridded(step, 1)`).
    pub fn gridded_on_rings(&self, step_degrees: f64) -> DirectGrid {
        match self.measured_rows(0.01) {
            Some(rows) => self.gridded_rows(&rows),
            None => self.gridded(step_degrees, 1.0),
        }
    }
}

#[thermite::no_panic_all]
impl DirectGrid {
    /// The longest onset delay of the source set, in samples.
    #[inline(always)]
    pub fn max_delay(&self) -> f64 {
        self.max_delay
    }

    /// Cells per side of an octahedral map, `None` for a ring layout.
    #[inline(always)]
    pub fn size(&self) -> Option<usize> {
        match self.layout {
            Layout::Octahedral { n, .. } => Some(n),
            Layout::Rings { .. } => None,
        }
    }

    /// Stored samples (directions). Memory is `samples() (2 len + 2)` `f32`s.
    #[inline(always)]
    pub fn samples(&self) -> usize {
        self.delays.len()
    }

    /// Sample index of cell `(i, j)` of an `n x n` map, either of which may be one cell
    /// outside the square: the map continues mirrored across each edge (pbrt-v4's
    /// `WrapEqualAreaSquare` on cell centres).
    #[inline(always)]
    fn wrap(n: usize, i: isize, j: isize) -> usize {
        let n = n as isize;
        let (mut i, mut j) = (i, j);
        if i < 0 {
            (i, j) = (-1 - i, n - 1 - j);
        } else if i >= n {
            (i, j) = (2 * n - 1 - i, n - 1 - j);
        }
        if j < 0 {
            (i, j) = (n - 1 - i, -1 - j);
        } else if j >= n {
            (i, j) = (n - 1 - i, 2 * n - 1 - j);
        }
        (j * n + i) as usize
    }

    /// Bilinearly interpolated filters (into `left`, `right`, `len` taps each) and onset
    /// delays (samples) for unit direction `dir`.
    ///
    /// # Panics
    ///
    /// If `left` or `right` is not `len` long.
    #[may_panic]
    pub fn lookup(&self, dir: [f32; 3], left: &mut [f32], right: &mut [f32]) -> [f32; 2] {
        let len = self.len;
        assert!(left.len() == len && right.len() == len, "filters must be len taps");
        let corners = match &self.layout {
            Layout::Octahedral { n, warp } => {
                let n = *n;
                let (u, v) = warp.sphere_to_square(dir);
                // Continuous cell coordinates: cell `i` is centred at `i + 1/2`.
                let (x, y) = (u * n as f32 - 0.5, v * n as f32 - 0.5);
                let (fx, fy) = (<f32 as FloatElement>::floor(x), <f32 as FloatElement>::floor(y));
                let (i0, j0) = (fx as isize, fy as isize);
                let (wx, wy) = (x - fx, y - fy);
                [
                    (Self::wrap(n, i0, j0), (1.0 - wx) * (1.0 - wy)),
                    (Self::wrap(n, i0 + 1, j0), wx * (1.0 - wy)),
                    (Self::wrap(n, i0, j0 + 1), (1.0 - wx) * wy),
                    (Self::wrap(n, i0 + 1, j0 + 1), wx * wy),
                ]
            }
            Layout::Rings {
                elevation,
                count,
                start,
                azimuth,
            } => {
                let el = dir[2].clamp(-1.0, 1.0).scalar_asin();
                let az = dir[1].scalar_atan2(dir[0]);
                // Rows `k` and `k + 1` bracket `el` (the poles are the first and last rows).
                let k = elevation.partition_point(|&e| e <= el).clamp(1, elevation.len() - 1) - 1;
                let wy = ((el - elevation[k]) / (elevation[k + 1] - elevation[k])).clamp(0.0, 1.0);
                let mut corners = [(0, 0.0f32); 4];
                for (h, (r, w)) in [(k, 1.0 - wy), (k + 1, wy)].into_iter().enumerate() {
                    let c = count[r];
                    // Continuous sample position along the row, wrapped into `[0, c]` (`c`
                    // itself only by rounding, where it means sample 0).
                    let a = (az - azimuth[r]) * (c as f32 / core::f32::consts::TAU);
                    let a = a - <f32 as FloatElement>::floor(a / c as f32) * c as f32;
                    let fa = <f32 as FloatElement>::floor(a);
                    let (i0, i1) = ring_pair(fa as usize, c);
                    let wx = a - fa;
                    corners[2 * h] = (start[r] + i0, w * (1.0 - wx));
                    corners[2 * h + 1] = (start[r] + i1, w * wx);
                }
                corners
            }
        };
        left.fill(0.0);
        right.fill(0.0);
        let mut delay = [0.0f32; 2];
        for (p, w) in corners {
            let f = &self.filters[p * 2 * len..][..2 * len];
            for t in 0..len {
                left[t] += w * f[t];
                right[t] += w * f[len + t];
            }
            delay[0] += w * self.delays[p][0];
            delay[1] += w * self.delays[p][1];
        }
        delay
    }
}

/// Renders `V::LANES` sources through per-lane HRIR filters and per-ear fractional
/// delays (cubic interpolation), summed into stereo frames.
///
/// [`set`](Self::set) gives a lane new filters and delays, and the next
/// [`process`](Self::process) crossfades from the old filters to the new ones (output
/// `y_old + t (y_new - y_old)`, `t` rising to 1 across the call: the same as
/// interpolating the coefficients) and ramps the delays linearly, so moving sources
/// neither click nor jump in time. A call after which no lane was `set` runs one filter
/// per ear instead of two: with `y_old == y_new` the crossfade is exactly `y_old`
/// (`0 t + y = y`), so skipping it changes no bit. The whole bank takes one path: the
/// filters run across all lanes at once, so a per-lane choice would save no work.
///
/// Optionally each ear also runs a first-order shelf per lane before its filter
/// ([`set_shelves`](Self::set_shelves), e.g. the near-field
/// [`NearField`](super::near::NearField) model). The default is the identity, which
/// passes samples through unchanged. Shelf coefficients ramp linearly across each call.
///
/// Filters of 32, 64 or 128 taps run a kernel specialized for that length (constant
/// trip counts). Other lengths run the same kernel with a runtime count.
///
/// Memory: a caller's slice of [`buffer_len`](Self::buffer_len) elements (input ring,
/// per-ear filter histories, old and new filters).
#[derive(Debug, Clone)]
pub struct DirectBank<V: FloatVectorWithBits> {
    len: usize,
    /// History period in rows, `len + SPAN`.
    period: usize,
    ring: LaneRing,
    /// Slot of the next row in the doubled per-ear histories (`0..period`).
    pos: usize,
    delay: [V; 2],
    target: [V; 2],
    lo: V,
    hi: V,
    /// Some lane's filters changed since the last call.
    dirty: bool,
    /// Per ear: shelf `(b0, b1, p)` now and at the end of the next call.
    shelf: [[V; 3]; 2],
    shelf_to: [[V; 3]; 2],
    /// Per ear: shelf input and output one sample ago.
    shelf_state: [[V; 2]; 2],
    /// How filter changes crossfade.
    pub crossfade: Crossfade,
}

/// How [`DirectBank`] moves from old filters to new ones across a call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Crossfade {
    /// Both filters run every frame and their outputs blend with a weight rising each
    /// sample: exact interpolation of the filter coefficients, two dot products per frame.
    #[default]
    Sample,
    /// Every 8 frames the filters themselves are blended at the tile's mid-point weight
    /// and one filter runs: about 1.1 dot products per frame, with the weight moving in
    /// steps of `8 / frames` instead of `1 / frames`.
    Tile,
}

/// Frames per tile while no filter changes (one accumulator chain per frame).
const STEADY_TILE: usize = 8;
/// Frames per tile while crossfading (two chains per frame: old and new filters).
const FADE_TILE: usize = 4;
/// Rows the history keeps beyond `len`, so a tile can write all its rows before reading
/// `len + tile - 1` of them.
const SPAN: usize = STEADY_TILE - 1;

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits> DirectBank<V>
where
    <V::Bits as GenericVector>::Element: NumCast,
    V::Bits: VectorIndices<V>,
{
    /// A bank for `len`-tap filters and delays up to `max_delay` samples, all lanes
    /// silent (zero filters) at the shortest delay.
    #[inline(always)]
    pub fn new(len: usize, max_delay: usize) -> Self {
        let lo: V = thermite::const_splat!(ratio <V::Element>: 100001 / 100000);
        let (ring, max_delay) = LaneRing::for_delay(max_delay, 3, 4);
        let hi = V::splat(<V::Element as thermite::element::FloatElement>::from_int(
            max_delay as thermite::LargeInt,
        ))
        .max(lo);
        let identity = [V::ONE, V::ZERO, V::ZERO];
        Self {
            len,
            period: len.saturating_add(SPAN),
            ring,
            pos: 0,
            delay: [lo; 2],
            target: [lo; 2],
            lo,
            hi,
            dirty: false,
            shelf: [identity; 2],
            shelf_to: [identity; 2],
            shelf_state: [[V::ZERO; 2]; 2],
            crossfade: Crossfade::Sample,
        }
    }

    /// Elements of memory [`process`](Self::process) needs: the input ring, two doubled
    /// histories, old, new and (for [`Crossfade::Tile`]) blended filters.
    #[inline(always)]
    pub fn buffer_len(&self) -> usize {
        // Saturating: `process` checks the buffer against this once and then reads its
        // regions unchecked, so a wrapped length would let a short buffer through.
        let rows = self.period.saturating_mul(4).saturating_add(self.len.saturating_mul(6));
        self.ring.len::<V>().saturating_add(rows.saturating_mul(V::LANES))
    }

    /// Offsets of the per-ear histories, old filters and new filters in the buffer.
    #[inline(always)]
    fn layout(&self) -> (usize, usize, usize) {
        let l = V::LANES;
        let hist = self.ring.len::<V>();
        let old = hist + 4 * self.period * l;
        (hist, old, old + 2 * self.len * l)
    }

    /// Gives lane `lane` first-order shelves per ear (left, right), reached by the end of
    /// the next [`process`](Self::process). Each ear's delayed signal runs through its
    /// shelf before the HRIR filter.
    ///
    /// # Panics
    ///
    /// If `lane` is out of range.
    #[inline(always)]
    #[may_panic]
    pub fn set_shelves(&mut self, lane: usize, shelves: [Shelf<V::Element>; 2]) {
        assert!(lane < V::LANES, "lane in range");
        for (ear, s) in shelves.into_iter().enumerate() {
            let to = &mut self.shelf_to[ear];
            to[0] = to[0].insertv(lane, s.b0);
            to[1] = to[1].insertv(lane, s.b1);
            to[2] = to[2].insertv(lane, s.p);
        }
    }

    /// Gives lane `lane` the filters `left` and `right` (`len` taps each) and onset
    /// delays `delays` (samples, per ear), reached by the end of the next
    /// [`process`](Self::process).
    ///
    /// # Panics
    ///
    /// If a filter is not `len` taps or `lane` is out of range.
    #[inline(always)]
    #[may_panic]
    pub fn set(
        &mut self,
        buf: &mut [V::Element],
        lane: usize,
        left: &[V::Element],
        right: &[V::Element],
        delays: [V::Element; 2],
    ) {
        let (len, l) = (self.len, V::LANES);
        assert!(
            left.len() == len && right.len() == len && lane < l,
            "filters must be len taps, lane in range"
        );
        let (_, _, new) = self.layout();
        // Stored reversed, so a dot product with the history runs oldest to newest.
        for (ear, f) in [left, right].into_iter().enumerate() {
            let base = new + ear * len * l;
            for k in 0..len {
                buf[base + (len - 1 - k) * l + lane] = f[k];
            }
        }
        for ear in 0..2 {
            self.target[ear] = self.target[ear].insertv(lane, delays[ear]);
        }
        self.dirty = true;
    }

    /// Renders `input` (`[T][LANES]`, one sample of every source per frame) and adds the
    /// sum over sources to `output` (stereo frames `[T][2]`).
    ///
    /// # Panics
    ///
    /// If `buf` is shorter than [`buffer_len`](Self::buffer_len) or the frame counts
    /// differ.
    #[inline(always)]
    #[may_panic]
    pub fn process(&mut self, buf: &mut [V::Element], input: &[V::Element], output: &mut [V::Element]) {
        direct_process::<V>(self, buf, input, output);
    }

    /// Clears the signal memory (rings, histories and shelf states), keeping filters,
    /// delays and shelves.
    ///
    /// # Panics
    ///
    /// If `buf` is shorter than [`buffer_len`](Self::buffer_len).
    #[inline(always)]
    #[may_panic]
    pub fn reset(&mut self, buf: &mut [V::Element]) {
        let (_, old, _) = self.layout();
        buf[..old].fill(V::Element::ZERO);
        self.ring.reset();
        self.pos = 0;
        self.shelf_state = [[V::ZERO; 2]; 2];
    }
}

/// `T` frames of `F` filters at once: `acc[g][j] = sum_i f_g[i] w[i + j]` over `taps`
/// rows of `V`, one accumulator per frame and filter, summed oldest row first (so every
/// frame's sum is the same sequence of operations whatever `T` and `F`). Each filter row
/// is loaded once per tile instead of once per frame.
#[inline(always)]
fn convolve<V: FloatVector, const T: usize, const F: usize>(
    filters: [&[V::Element]; F],
    window: &[V::Element],
    taps: usize,
) -> [[V; T]; F] {
    let l = V::LANES;
    // Checked: a wrapped length would pass a short slice to the unchecked loads.
    let window_rows = match taps.checked_add(T - 1) {
        Some(r) => r.checked_mul(l),
        None => None,
    };
    assert!(matches!(window_rows, Some(n) if window.len() >= n), "window too short");
    let filter_len = taps.checked_mul(l);
    let mut g = 0;
    while g < F {
        assert!(matches!(filter_len, Some(n) if filters[g].len() >= n), "filter too short");
        g += 1;
    }
    let w = window.as_ptr();
    let mut acc = [[V::ZERO; T]; F];
    let mut i = 0;
    while i < taps {
        let mut g = 0;
        while g < F {
            // SAFETY: `i < taps` and `j < T`, so every row read lies inside the lengths
            // asserted above, and `load` needs only element alignment.
            let c = unsafe { V::load(filters[g].as_ptr().add(i * l)) };
            let mut j = 0;
            while j < T {
                acc[g][j] = c.mul_adde(unsafe { V::load(w.add((i + j) * l)) }, acc[g][j]);
                j += 1;
            }
            g += 1;
        }
        i += 1;
    }
    acc
}

/// `mixed = old + t (new - old)`, row by row (`t` per lane).
#[inline(always)]
#[thermite::no_panic]
fn blend<V: FloatVector>(old: &[V::Element], new: &[V::Element], mixed: &mut [V::Element], t: V) {
    let l = V::LANES;
    let rows = mixed.len() / l;
    let (old, new) = (&old[..rows * l], &new[..rows * l]);
    let mut r = 0;
    while r < rows {
        let a = V::from_slice(&old[r * l..][..l]);
        (V::from_slice(&new[r * l..][..l]) - a)
            .mul_adde(t, a)
            .copy_to_slice(&mut mixed[r * l..][..l]);
        r += 1;
    }
}

/// Per-sample increments of a call's ramps.
struct Steps<V> {
    delay: [V; 2],
    shelf: [[V; 3]; 2],
    dt: V,
}

/// `T` frames: writes their input rows, delays and shelves both ears into the histories,
/// then convolves the tile with `F` filters per ear (`F = 2`: old and new, crossfaded by
/// `t`) and adds the lane sums to `out` (`T` stereo frames). `K` is the filter length,
/// or 0 for the bank's runtime length.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
#[thermite::no_panic]
fn tile<V: FloatVectorWithBits, const K: usize, const T: usize, const F: usize>(
    bank: &mut DirectBank<V>,
    steps: &Steps<V>,
    t: &mut V,
    ring_buf: &mut [V::Element],
    hists: &mut [V::Element],
    filters: [&[V::Element]; F],
    input: &[V::Element],
    out: &mut [V::Element],
) where
    <V::Bits as GenericVector>::Element: NumCast,
    V::Bits: VectorIndices<V>,
{
    let (l, p) = (V::LANES, bank.period);
    let taps = if K == 0 { bank.len } else { K };
    let pos0 = bank.pos;
    let mut ts = [V::ZERO; T];
    let mut j = 0;
    while j < T {
        bank.ring.push::<V>(ring_buf, V::from_slice(&input[j * l..][..l]));
        *t += steps.dt;
        ts[j] = *t;
        let slot = if pos0 + j >= p { pos0 + j - p } else { pos0 + j };
        let mut ear = 0;
        while ear < 2 {
            bank.delay[ear] += steps.delay[ear];
            let tap = bank.delay[ear].max(bank.lo).min(bank.hi);
            let floor = tap.floor();
            // SAFETY: `ring_buf` is the ring's `len` elements (`layout`).
            let x = unsafe { bank.ring.cubic::<V>(ring_buf, floor.cast::<V::Bits>(), tap - floor) };
            let s = &mut bank.shelf[ear];
            let mut c = 0;
            while c < 3 {
                s[c] += steps.shelf[ear][c];
                c += 1;
            }
            let [x1, y1] = bank.shelf_state[ear];
            let y = s[0].mul_adde(x, s[1].mul_adde(x1, s[2] * y1));
            bank.shelf_state[ear] = [x, flush::<V, DefaultAudioPolicy>(y)];
            // The doubled history: each row at `slot` and `slot + period`, so any
            // `len + T - 1` consecutive rows are contiguous.
            let h = &mut hists[ear * 2 * p * l..][..2 * p * l];
            y.copy_to_slice(&mut h[slot * l..][..l]);
            y.copy_to_slice(&mut h[(slot + p) * l..][..l]);
            ear += 1;
        }
        j += 1;
    }
    // Row `t0 - taps + 1` (the oldest the first frame reads) sits `taps - 1` slots before
    // `pos0`, i.e. `SPAN + 1` after it modulo the period.
    let start = if pos0 + SPAN + 1 >= p {
        pos0 + SPAN + 1 - p
    } else {
        pos0 + SPAN + 1
    };
    let mut ear = 0;
    while ear < 2 {
        let window = &hists[(ear * 2 * p + start) * l..][..(taps + T - 1) * l];
        let mut per_ear = [&filters[0][..0]; F];
        let mut g = 0;
        while g < F {
            per_ear[g] = &filters[g][ear * taps * l..][..taps * l];
            g += 1;
        }
        let acc = convolve::<V, T, F>(per_ear, window, taps);
        let mut j = 0;
        while j < T {
            let y = if F == 2 {
                (acc[F - 1][j] - acc[0][j]).mul_adde(ts[j], acc[0][j])
            } else {
                acc[0][j]
            };
            out[2 * j + ear] = out[2 * j + ear] + y.sum_elements();
            j += 1;
        }
        ear += 1;
    }
    bank.pos = if pos0 + T >= p { pos0 + T - p } else { pos0 + T };
}

/// A call's frames for `K`-tap filters (`K = 0`: the bank's runtime length): tiles of
/// [`FADE_TILE`] frames with two filters per ear if some lane changed filters, else
/// tiles of [`STEADY_TILE`] with one, and leftover frames one at a time.
#[inline(always)]
#[thermite::no_panic]
fn run<V: FloatVectorWithBits, const K: usize>(
    bank: &mut DirectBank<V>,
    buf: &mut [V::Element],
    input: &[V::Element],
    output: &mut [V::Element],
) where
    <V::Bits as GenericVector>::Element: NumCast,
    V::Bits: VectorIndices<V>,
{
    let l = V::LANES;
    let frames = input.len() / l;
    let (hist, old, new) = bank.layout();
    let (ring_buf, rest) = buf.split_at_mut(hist);
    let (hists, filters) = rest.split_at_mut(old - hist);
    let (old_f, rest) = filters.split_at_mut(new - old);
    let (new_f, mixed) = rest.split_at_mut(old_f.len());
    let mixed = &mut mixed[..old_f.len()];

    let n = V::splat(<V::Element as thermite::element::FloatElement>::from_int(
        frames as thermite::LargeInt,
    ));
    let dt = V::ONE / n;
    let mut shelf = [[V::ZERO; 3]; 2];
    for (ear, s) in shelf.iter_mut().enumerate() {
        for (c, v) in s.iter_mut().enumerate() {
            *v = (bank.shelf_to[ear][c] - bank.shelf[ear][c]) * dt;
        }
    }
    let steps = Steps {
        delay: [
            (bank.target[0] - bank.delay[0]) * dt,
            (bank.target[1] - bank.delay[1]) * dt,
        ],
        shelf,
        dt,
    };
    let mut t = V::ZERO;
    let mut f = 0;
    if bank.dirty && bank.crossfade == Crossfade::Tile {
        let width = V::splat(<V::Element as thermite::element::FloatElement>::from_int(
            STEADY_TILE as thermite::LargeInt,
        ));
        let half: V = thermite::const_splat!(ratio <V::Element>: 1 / 2);
        while f + STEADY_TILE <= frames {
            // The tile's mid-point weight: frames f+1 ..= f+8 have weights (f+1)/n .. (f+8)/n.
            let tc = (t + half * (width + V::ONE) * dt).min(V::ONE);
            blend::<V>(old_f, new_f, mixed, tc);
            let (x, out) = (
                &input[f * l..][..STEADY_TILE * l],
                &mut output[2 * f..][..2 * STEADY_TILE],
            );
            tile::<V, K, STEADY_TILE, 1>(bank, &steps, &mut t, ring_buf, hists, [&*mixed], x, out);
            f += STEADY_TILE;
        }
        while f < frames {
            blend::<V>(old_f, new_f, mixed, (t + dt).min(V::ONE));
            let (x, out) = (&input[f * l..][..l], &mut output[2 * f..][..2]);
            tile::<V, K, 1, 1>(bank, &steps, &mut t, ring_buf, hists, [&*mixed], x, out);
            f += 1;
        }
        old_f.copy_from_slice(new_f);
        bank.dirty = false;
    } else if bank.dirty {
        while f + FADE_TILE <= frames {
            let (x, out) = (&input[f * l..][..FADE_TILE * l], &mut output[2 * f..][..2 * FADE_TILE]);
            tile::<V, K, FADE_TILE, 2>(bank, &steps, &mut t, ring_buf, hists, [&*old_f, &*new_f], x, out);
            f += FADE_TILE;
        }
        while f < frames {
            let (x, out) = (&input[f * l..][..l], &mut output[2 * f..][..2]);
            tile::<V, K, 1, 2>(bank, &steps, &mut t, ring_buf, hists, [&*old_f, &*new_f], x, out);
            f += 1;
        }
        old_f.copy_from_slice(new_f);
        bank.dirty = false;
    } else {
        while f + STEADY_TILE <= frames {
            let (x, out) = (
                &input[f * l..][..STEADY_TILE * l],
                &mut output[2 * f..][..2 * STEADY_TILE],
            );
            tile::<V, K, STEADY_TILE, 1>(bank, &steps, &mut t, ring_buf, hists, [&*new_f], x, out);
            f += STEADY_TILE;
        }
        while f < frames {
            let (x, out) = (&input[f * l..][..l], &mut output[2 * f..][..2]);
            tile::<V, K, 1, 1>(bank, &steps, &mut t, ring_buf, hists, [&*new_f], x, out);
            f += 1;
        }
    }
    bank.delay = bank.target;
    bank.shelf = bank.shelf_to;
}

#[thermite::dispatch(V)]
fn direct_process<V: FloatVectorWithBits>(
    bank: &mut DirectBank<V>,
    buf: &mut [V::Element],
    input: &[V::Element],
    output: &mut [V::Element],
) where
    <V::Bits as GenericVector>::Element: NumCast,
    V::Bits: VectorIndices<V>,
{
    let l = V::LANES;
    let frames = input.len() / l;
    assert!(
        input.len() == frames * l && output.len() == 2 * frames,
        "frame counts differ"
    );
    assert!(buf.len() >= bank.buffer_len(), "buffer too short");
    if frames == 0 {
        return;
    }
    match bank.len {
        32 => run::<V, 32>(bank, buf, input, output),
        64 => run::<V, 64>(bank, buf, input, output),
        128 => run::<V, 128>(bank, buf, input, output),
        _ => run::<V, 0>(bank, buf, input, output),
    }
}
