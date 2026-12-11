//! The impulse response of a forest: sound from a source scattering off a random stand of
//! hard cylindrical trunks on its way to a listener.
//!
//! ```text
//! cargo run -p thermite-audio --example forest_reverb --release --features realfft
//! cargo run -p thermite-audio --example forest_reverb --release --features realfft -- path/to/out_dir --seed 7 --trees 300 --bounces 3
//! ```
//!
//! - `--seed N` picks the forest.
//! - `--distance D` puts the listener `D` meters from the source (default 20), in a
//!   direction the seed picks. Farther means more reverb against the direct sound, and
//!   a deeper ground dip: at 100 m it takes 15-19 dB out of 160-630 Hz.
//! - `--trees N` (default 1000, 250 per hectare) and `--bounces N` (default 2) set the
//!   forest's size and the most scatterings per path. There are `trees * (trees -
//!   1)^(bounces - 1)` paths per ear: the defaults make 1 million, a fraction of a
//!   second on 16 cores, and 3 bounces suits a few hundred trees.
//! - `--spreading X` is the spreading-loss exponent, `$(d_0 / s)^X$` per segment `s`:
//!   1/2 (default, the original's) is cylindrical, the 2D model taken literally, with
//!   trunks of infinite height and no sky. 1 is spherical, sound escaping upward.
//! - `--original-spreading` applies it to the whole path length instead, as the
//!   original does (below).
//! - `--brush N` (default 10 stems per square meter, 5 mm radius) adds underbrush to
//!   the extinction. `--bark M` (default 0.01) and `--ground-roughness M` (default
//!   0.03) are rms roughness heights in meters for the trunks and the floor. All three
//!   only take energy out for now (see the additions below), and 0 disables each.
//! - `--minphase` makes each leg's response minimum phase.
//! - `--no-air`, `--no-extinction` and `--no-ground` drop the additions to the original
//!   model (below). With all three, `--original-spreading` and `--trees 10 --bounces 5`,
//!   this is the original setup.
//!
//! The algorithm is Travis Wiens' Forest Reverb Generator
//! (<https://www.mathworks.com/matlabcentral/fileexchange/20764-forest-reverb-generator/>):
//!
//! 1. Scatter the trees, source and listener uniformly over a 200 m square (no trunk
//!    within 1 m of the source or listener), trunk radii in 0.1...0.2 m. Here the
//!    listener is instead a set distance from the source.
//! 2. For every leg `A -> tree -> B`, the far-field pressure gain of a plane wave
//!    scattered by a rigid cylinder of radius `a` through angle `$\varphi$` (Morse,
//!    _Vibration and Sound_, 1948, p. 347), at 1 m from the trunk:
//!
//!    ```math
//!    G(f) = \sqrt{\frac{2}{\pi k}} \sum_{m=0}^{M} \epsilon_m \sin\gamma_m e^{-i\gamma_m}
//!    \cos m\varphi, \qquad \tan\gamma_m = -\frac{J'_m(ka)}{Y'_m(ka)}
//!    ```
//!
//!    with `$k = 2\pi f / c$`, `$\epsilon_0 = 1$`, `$\epsilon_{m>0} = 2$`, and
//!    `$M = \lceil 1.1 ka + 9.7 \rceil$` terms (about `1e-6` truncation error). Each
//!    response is sampled on a 512-point DFT grid and lowpassed by a zero-phase 4th-order
//!    Butterworth at 17 kHz, optionally converted to minimum phase.
//! 3. Every tree sequence of up to `bounces` scatterings with no tree twice in a row is
//!    a path: the product of its legs' responses, delayed by its length over `c = 340
//!    m/s` and attenuated by cylindrical spreading. The paths' impulses (96 samples of
//!    pre-echo) sum onto the direct path.
//!
//! The original spreads over the whole path length, `$(d_0 / \sum_i s_i)^{1/2}$`. Morse's
//! gain is the scattered pressure 1 m from the trunk, which then spreads again from the
//! trunk, so here each segment spreads on its own, `$\prod_i (d_0 / s_i)^{1/2}$`
//! (segments under 1 m, in the near field, unattenuated): a 50 + 50 m path is 14 dB
//! quieter than the original makes it, and a trunk 2 m from the listener louder.
//!
//! Two losses are added, both applied to every path's spectrum, the direct one included:
//!
//! - Air: the filter of [`AirTable`] for the path's length (three pole-zero sections
//!   fitted to ISO 9613-1 at 20 C, 50% humidity), as its exact frequency response.
//!   Without it the late echoes stay as bright as the early ones. At 1 km, ISO 9613-1
//!   puts 10 kHz about 160 dB down.
//! - The trunks: Foldy's coherent extinction `$e^{-n \sigma(f) d / 2}$` over the path
//!   length `d`, with `n` trees per unit area and `$\sigma$` their mean scattering
//!   width (Morse's `$\frac{4}{k} \sum_m \epsilon_m \sin^2\gamma_m$`, all of it
//!   extinction for a rigid trunk). Each enumerated path is one scattering sequence,
//!   and extinction is what every other trunk takes out of it along the way. The original
//!   omits it, which holds for its 10 trees (a 670 m mean free path) but not for a
//!   real stand: at 250 per hectare the high-frequency mean free path is about 65 m,
//!   and without extinction the response builds for half a second, then stops at the
//!   forest edge.
//!
//! And a ground reflection on every path. The trunks are vertical, so they are their
//! own images in the forest floor, and each path has exactly one image: the same
//! horizontal route `L` with the source mirrored below the floor, climbing `$h_s + h_r$`
//! (1.5 m and 1.6 m) instead of `$h_r - h_s$` over it. The image adds `$r\,Q(f)
//! e^{-i\omega\tau}$` to the path's spectrum: `$\tau = (R_2 - R_1) / c$` with `$R_{1,2} =
//! \sqrt{L^2 + (h_r \mp h_s)^2}$`, `r` the extra spreading of its longer segments, and
//! `Q` the floor's spherical-wave reflection coefficient for a soft porous ground
//! (Delany-Bazley, 40 kPa s/m^2, see [`ground_q`]), tabulated over `L`. At 100 m that is
//! the classic ground effect: a 19 dB dip near 250 Hz, a few dB of gain above 2 kHz.
//! Scattering angles and the other losses stay in the horizontal plane, where the
//! elevation angles are a few degrees.
//!
//! The clutter too small to enumerate is statistical:
//!
//! - Underbrush is a density of thin rigid stems whose Morse scattering widths join the
//!   trunks' in the extinction.
//! - Rough bark and a rough floor scale the coherent (specular) responses by the
//!   Kirchhoff factor `$e^{-2 (k h \sin\theta)^2}$` for rms height `h`, `$\theta$` the
//!   grazing angle: `$\varphi / 2$` off a trunk scattering through `$\varphi$`, `$\psi$`
//!   off the floor.
//!
//! What all three scatter is lost rather than redistributed: the diffuse field it would
//! become is not modeled.
//!
//! What differs from the MATLAB script in method, not result:
//!
//! - `$\sin\gamma\,e^{-i\gamma} = -i J'_m / H'_m$` (with `$H = J + iY$`) is a complex
//!   quotient, no arctangent, and the series splits as `$\sum_m A_m(f) \cos m\varphi$`.
//! - Trunk radii come in 16 classes. Each class's legs are tabulated once at 1025
//!   scattering angles over `$[0, \pi]$` (the Bessel terms with the bins in `f64`
//!   lanes, a thread per class), and a leg is the linear interpolation of two rows,
//!   within about `2e-3` of the series.
//! - The `filtfilt` Butterworth is applied as its exact zero-phase magnitude response
//!   `$1 / (1 + (\tan(\pi f / f_s) / \tan(\pi f_c / f_s))^8)$`, the squared bilinear
//!   Butterworth magnitude, rather than by filtering the impulse three times over.
//! - Paths are walked depth-first, so a path's leg product extends its prefix's, one
//!   complex multiply per bin per new leg, in `f32` lanes, the first trees strided
//!   across threads. The whole 512-sample impulse is kept rather than 300 samples of it.
//!
//! Trunks do not occlude one another's legs (as in the original). Extinction stands in
//! for that on average.
//!
//! There are two listeners 20 cm apart (left and right ears, both facing +y) for a stereo
//! response, and each path ends at each ear. Writes, to `renders/` by default:
//!
//! - `forest_ir.wav`: the stereo impulse response, direct sound at sample 0.
//! - `forest_strum.wav`: a strum of open G major (extended Karplus-Strong strings 75 ms
//!   apart) played at the source, as heard at the listener.
//!
//! Both are 44.1 kHz float WAVs normalized to a -1 dBFS peak.

use std::f64::consts::PI;
use std::path::{Path, PathBuf};
use std::time::Instant;

use num_traits::NumCast;
use thermite::math::{TranscendentalMath, TranscendentalMathWithPolicy};
use thermite::prelude::*;
use thermite_dsp::conv::{FftBackend, RealFft, Upols};
use thermite_dsp::node::OwnedBlock;
use thermite_audio::spatial::distance::AirTable;
use thermite_audio::synths::pluck::{Strum, render_strum, strum_buffer_len};
use thermite_complex::Complex;
use thermite_complex::prelude::ComplexSpecialMath;
use thermite_special::bessel::{J, Y};
use thermite_special::{BesselOrder, SpecialMath};

const RATE: u32 = 44_100;
const FS: f64 = RATE as f64;
/// Defaults for `--trees` and `--bounces`, the most scatterings along one path. The path
/// count grows as `trees * (trees - 1)^(bounces - 1)`.
const TREES: usize = 1000;
const BOUNCES: usize = 2;
/// The forest is `[-HALF_WIDTH, HALF_WIDTH]^2`, in meters.
const HALF_WIDTH: f64 = 100.0;
/// Trunk radii: `RADIUS_CLASSES` evenly spaced classes across this range (m).
const RADIUS: [f64; 2] = [0.1, 0.2];
const RADIUS_CLASSES: usize = 16;
/// Scattering angles tabulated over `[0, pi]`, linearly interpolated between.
const ANGLES: usize = 1024;
/// Defaults for `--brush` (underbrush stems per square meter, each a rigid cylinder of
/// radius `STEM_RADIUS` m), `--bark` and `--ground-roughness` (rms roughness heights,
/// m).
const BRUSH: f64 = 10.0;
const STEM_RADIUS: f64 = 0.005;
const BARK: f64 = 0.01;
const GROUND_ROUGHNESS: f64 = 0.03;
/// Default for `--distance`, source to listener (m).
const DISTANCE: f64 = 20.0;
/// No trunk stands closer than this to the source or the listener (m).
const CLEARANCE: f64 = 1.0;
/// Default for `--spreading`, the exponent of the spreading loss: 1 spherical, 1/2
/// cylindrical (the original's), 0 plane wave.
const SPREADING: f64 = 0.5;
/// Gain `G0` at distance `D0` (meters).
const D0: f64 = 1.0;
const G0: f64 = 1.0;
/// Speed of sound, m/s.
const C: f64 = 340.0;
/// DFT size of each leg's response.
const N_FFT: usize = 512;
const BINS: usize = N_FFT / 2 + 1;
/// Bins padded to whole vectors at any width.
const NB: usize = BINS.div_ceil(16) * 16;
/// Zero-phase Butterworth cutoff (Hz). 0 disables it.
const CUTOFF: f64 = 17_000.0;
/// Samples of each path impulse placed before its arrival (pre-echo). The rest of its
/// `N_FFT` samples follow. Both parts are whole vectors at any width.
const PRE: usize = 96;
const EAR_SPACING: f64 = 0.2;
/// Air: temperature (C), relative humidity (%), pressure (kPa), and the filter's
/// first-order sections.
const TEMP_C: f64 = 20.0;
const HUMIDITY: f64 = 50.0;
const KPA: f64 = 101.325;
const AIR_SECTIONS: usize = 3;
/// The convolver's block size.
const BLOCK: usize = 256;
/// Source and ear heights above the forest floor (m), the floor's flow resistivity (Pa
/// s/m^2), and the density of air (kg/m^3).
const SOURCE_HEIGHT: f64 = 1.5;
const EAR_HEIGHT: f64 = 1.6;
const FLOW_RESISTIVITY: f64 = 40_000.0;
const AIR_DENSITY: f64 = 1.2;
/// The ground reflection is tabulated at this many horizontal path lengths, log-spaced
/// over `[GROUND_MIN, GROUND_MAX]` m and linearly interpolated in `ln L`.
const GROUND_LENGTHS: usize = 512;
const GROUND_MIN: f64 = 1.0;
const GROUND_MAX: f64 = 4000.0;

/// Index of the source in [`Forest::points`]. Tree `t` is `1 + t`, then the two ears.
const SOURCE: usize = 0;

fn main() -> Result<(), hound::Error> {
    let mut dir = PathBuf::from("renders");
    let (mut seed, mut trees, mut bounces) = (1u64, TREES, BOUNCES);
    let mut minphase = false;
    let mut air = true;
    let mut extinction = true;
    let mut ground = true;
    let mut spreading = SPREADING;
    let mut original_spreading = false;
    let mut distance = DISTANCE;
    let (mut brush, mut bark, mut ground_roughness) = (BRUSH, BARK, GROUND_ROUGHNESS);
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = |name: &str| -> f64 {
            args.next()
                .and_then(|s| s.parse().ok())
                .unwrap_or_else(|| panic!("{name} takes a number"))
        };
        match arg.as_str() {
            "--seed" => seed = value("--seed") as u64,
            "--trees" => trees = value("--trees") as usize,
            "--bounces" => bounces = value("--bounces") as usize,
            "--spreading" => spreading = value("--spreading"),
            "--distance" => distance = value("--distance"),
            "--brush" => brush = value("--brush"),
            "--bark" => bark = value("--bark"),
            "--ground-roughness" => ground_roughness = value("--ground-roughness"),
            "--original-spreading" => original_spreading = true,
            "--minphase" => minphase = true,
            "--no-air" => air = false,
            "--no-extinction" => extinction = false,
            "--no-ground" => ground = false,
            _ => dir = PathBuf::from(arg),
        }
    }
    assert!(trees >= 2 && bounces >= 1, "need two trees and one bounce");
    std::fs::create_dir_all(&dir)?;
    assert!(
        distance > 0.0 && distance < 2.0 * HALF_WIDTH,
        "--distance must fit in the forest"
    );
    let forest = Forest::new(seed, trees, distance);
    forest.print();
    let paths: f64 = (0..bounces).map(|r| trees as f64 * ((trees - 1) as f64).powi(r as i32)).sum();
    println!("{paths:.0} paths of 1 to {bounces} scatterings, to each ear");

    let out_dir: &Path = &dir;
    let forest = &forest;
    let options = Options {
        bounces,
        spreading,
        original_spreading,
        minphase,
        air,
        extinction,
        ground,
        brush,
        bark,
        ground_roughness,
    };
    thermite::dispatch_dyn!(for<S> |forest: &Forest, options: Options, out_dir: &Path| -> Result<(), hound::Error> {
        run::<f64xN, f32xN>(forest, options, out_dir)
    })
}

/// The command-line switches past the forest itself.
#[derive(Clone, Copy)]
struct Options {
    bounces: usize,
    spreading: f64,
    original_spreading: bool,
    minphase: bool,
    air: bool,
    extinction: bool,
    ground: bool,
    brush: f64,
    bark: f64,
    ground_roughness: f64,
}

/// SplitMix64, uniform in [0, 1).
struct Rng(u64);

impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }

    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.uniform()
    }
}

struct Forest {
    /// The source, the trees, then the two ears.
    points: Vec<[f64; 2]>,
    /// Each tree's radius class.
    class: Vec<usize>,
    trees: usize,
}

impl Forest {
    fn new(seed: u64, trees: usize, distance: f64) -> Self {
        let mut rng = Rng(seed);
        let point = |rng: &mut Rng| [rng.range(-HALF_WIDTH, HALF_WIDTH), rng.range(-HALF_WIDTH, HALF_WIDTH)];
        let inside = |p: [f64; 2]| p[0].abs() <= HALF_WIDTH && p[1].abs() <= HALF_WIDTH;
        // The listener `distance` from the source in a random direction, both inside.
        let (source, head) = loop {
            let source = point(&mut rng);
            let (s, c) = (core::f64::consts::TAU * rng.uniform()).sin_cos();
            let head = [source[0] + distance * c, source[1] + distance * s];
            if inside(head) {
                break (source, head);
            }
        };
        let mut points = vec![source];
        while points.len() < 1 + trees {
            let p = point(&mut rng);
            let clear = |q: [f64; 2]| (p[0] - q[0]).hypot(p[1] - q[1]) >= CLEARANCE;
            if clear(source) && clear(head) {
                points.push(p);
            }
        }
        points.push([head[0] - 0.5 * EAR_SPACING, head[1]]);
        points.push([head[0] + 0.5 * EAR_SPACING, head[1]]);
        let class = (0..trees)
            .map(|_| ((rng.uniform() * RADIUS_CLASSES as f64) as usize).min(RADIUS_CLASSES - 1))
            .collect();
        Self { points, class, trees }
    }

    /// Index of ear `e` in [`points`](Self::points).
    fn ear(&self, e: usize) -> usize {
        1 + self.trees + e
    }

    /// Trunk radius of class `class` (m).
    fn radius(class: usize) -> f64 {
        RADIUS[0] + (class as f64 + 0.5) / RADIUS_CLASSES as f64 * (RADIUS[1] - RADIUS[0])
    }

    fn distance(&self, a: usize, b: usize) -> f64 {
        let (p, q) = (self.points[a], self.points[b]);
        (q[0] - p[0]).hypot(q[1] - p[1])
    }

    /// Cosine of the scattering angle at `b` on the leg `a -> b -> c` (1 straight on,
    /// -1 straight back).
    fn cos_angle(&self, a: usize, b: usize, c: usize) -> f64 {
        let (p, q, r) = (self.points[a], self.points[b], self.points[c]);
        let u = [q[0] - p[0], q[1] - p[1]];
        let v = [r[0] - q[0], r[1] - q[1]];
        (u[0] * v[0] + u[1] * v[1]) / (u[0].hypot(u[1]) * v[0].hypot(v[1]))
    }

    fn print(&self) {
        let p = |q: [f64; 2]| format!("({:.2}, {:.2})", q[0], q[1]);
        let (l, r) = (self.points[self.ear(0)], self.points[self.ear(1)]);
        let hectares = (2.0 * HALF_WIDTH).powi(2) / 1e4;
        println!("source {}, listener {}", p(self.points[SOURCE]), p([0.5 * (l[0] + r[0]), 0.5 * (l[1] + r[1])]));
        println!(
            "{} trees over {hectares} ha ({:.0} per ha), source-listener distance {:.1} m",
            self.trees,
            self.trees as f64 / hectares,
            self.distance(SOURCE, self.ear(0))
        );
    }
}

/// Morse's series terms `A_m(f)` for a rigid cylinder of radius `a`, `m` in `0..terms`,
/// into `re` / `im` (`[terms][padded bins]`), zero past each bin's `M`. The bins in
/// `freqs` (Hz) must be nonzero, since the caller clears DC.
#[inline(always)]
fn cylinder_terms<D>(a: f64, freqs: &[f64], terms: usize, re: &mut [f64], im: &mut [f64])
where
    D: FloatVector<Element = f64> + SpecialMath,
{
    let l = D::LANES;
    let nb = freqs.len();
    let order = |m: usize| BesselOrder::Integer(D::Signed::splat(m as i64));
    for c in (0..nb).step_by(l) {
        let k = D::from_slice(&freqs[c..]) * D::splat(core::f64::consts::TAU / C);
        let x = k * D::splat(a);
        let scale = (D::splat(2.0 / core::f64::consts::PI) / k).sqrt();
        // Terms kept per bin: m <= ceil(1.1 x + 9.7), so m - 1 < 1.1 x + 9.7.
        let limit = x.mul_adde(D::splat(1.1), D::splat(9.7));

        let (mut j_prev, mut j_cur, mut j_next) = (D::ZERO, x.bessel_n::<J, 0>(), x.bessel_n::<J, 1>());
        let (mut y_prev, mut y_cur, mut y_next) = (D::ZERO, x.bessel_n::<Y, 0>(), x.bessel_n::<Y, 1>());
        for m in 0..terms {
            // J'_m = (J_{m-1} - J_{m+1}) / 2, J'_0 = -J_1, and Y' likewise.
            let (jd, yd) = if m == 0 {
                (-j_next, -y_next)
            } else {
                ((j_prev - j_next) * D::splat(0.5), (y_prev - y_next) * D::splat(0.5))
            };
            // eps_m sin(g) e^{-i g} = -i eps_m J' / (J' + i Y').
            let eps = if m == 0 { 1.0 } else { 2.0 };
            let g = scale * D::splat(eps) / jd.mul_adde(jd, yd * yd);
            let keep = limit.cmp_gt(D::splat(m as f64 - 1.0));
            let o = m * nb + c;
            keep.select(-(jd * yd * g), D::ZERO).copy_to_slice(&mut re[o..]);
            keep.select(-(jd * jd * g), D::ZERO).copy_to_slice(&mut im[o..]);

            (j_prev, j_cur, j_next) = (j_cur, j_next, x.bessel::<J>(order(m + 2)));
            (y_prev, y_cur, y_next) = (y_cur, y_next, x.bessel::<Y>(order(m + 2)));
        }
    }
}

/// `re + i im` replaced by the minimum-phase response of the same magnitude (real
/// cepstrum, folded), on the half spectrum of an `N_FFT`-point DFT.
fn minimum_phase(fft: &mut RealFft<f64>, re: &mut [f64], im: &mut [f64]) {
    let mut mag = [0.0; BINS];
    for b in 0..BINS {
        mag[b] = re[b].hypot(im[b]).ln().max(-100.0);
    }
    let mut cep = [0.0; N_FFT];
    fft.inverse(&mag, &[0.0; BINS], &mut cep);
    let n = N_FFT as f64;
    cep[0] /= n;
    for c in &mut cep[1..N_FFT / 2] {
        *c *= 2.0 / n;
    }
    cep[N_FFT / 2] /= n;
    cep[N_FFT / 2 + 1..].fill(0.0);
    let (mut zr, mut zi) = ([0.0; BINS], [0.0; BINS]);
    fft.forward(&cep, &mut zr, &mut zi);
    for b in 0..BINS {
        let (s, c) = zi[b].sin_cos();
        let e = zr[b].exp();
        re[b] = e * c;
        im[b] = e * s;
    }
}

/// Every leg's response by trunk class and scattering angle, `[class][angle][bin]` with
/// angles `pi j / ANGLES` for `j` in `0..=ANGLES`: lowpassed, optionally minimum phase.
struct LegTable {
    re: Vec<f32>,
    im: Vec<f32>,
    /// Each class's scattering width (m) per bin, `[class][bin]`.
    sigma: Vec<f64>,
}

/// Elements of one class's rows.
const CLASS_LEN: usize = (ANGLES + 1) * NB;

impl LegTable {
    /// The rows bracketing the scattering angle with cosine `cos_phi` for class `class`,
    /// and the upper row's interpolation weight.
    fn lookup(&self, class: usize, cos_phi: f64) -> Lerp {
        let s = cos_phi.clamp(-1.0, 1.0).acos() * (ANGLES as f64 / PI);
        let j = (s as usize).min(ANGLES - 1);
        let lo = class * CLASS_LEN + j * NB;
        Lerp {
            lo,
            hi: lo + NB,
            t: (s - j as f64) as f32,
        }
    }
}

/// A leg's response as `(1 - t) row[lo] + t row[hi]` of a [`LegTable`].
struct Lerp {
    lo: usize,
    hi: usize,
    t: f32,
}

/// Bin frequencies (Hz), DC moved to the first bin (the callers clear it).
fn bin_freqs() -> Vec<f64> {
    (0..NB).map(|b| b.max(1) as f64 * FS / N_FFT as f64).collect()
}

/// Terms of Morse's series kept for a cylinder of radius `a` at Nyquist, plus one.
fn series_terms(a: f64) -> usize {
    (1.1 * PI * FS / C * a + 9.7).ceil() as usize + 1
}

/// Morse's scattering width `(4 / k) sum eps_m sin^2(g_m)` (m) per bin into `sigma`,
/// from the series terms' imaginary parts `coef_im` (each `-sqrt(2 / (pi k)) eps_m
/// sin^2(g_m)`).
fn scattering_width(freqs: &[f64], terms: usize, coef_im: &[f64], sigma: &mut [f64]) {
    sigma.fill(0.0);
    for b in 1..BINS {
        let k = core::f64::consts::TAU * freqs[b] / C;
        let sum: f64 = (0..terms).map(|m| coef_im[m * NB + b]).sum();
        sigma[b] = -4.0 / k * sum / (2.0 / (PI * k)).sqrt();
    }
}

/// The scattering width per bin (m) of a rigid cylinder of radius `a`.
#[inline(always)]
fn cylinder_width<D>(a: f64) -> Vec<f64>
where
    D: FloatVector<Element = f64> + SpecialMath,
{
    let freqs = bin_freqs();
    let terms = series_terms(a);
    let (mut coef_re, mut coef_im) = (vec![0.0; terms * NB], vec![0.0; terms * NB]);
    cylinder_terms::<D>(a, &freqs, terms, &mut coef_re, &mut coef_im);
    let mut sigma = vec![0.0; NB];
    scattering_width(&freqs, terms, &coef_im, &mut sigma);
    sigma
}

/// Class `class`'s rows of the leg table into `re` / `im` ([`CLASS_LEN`] each), and its
/// scattering width per bin (m) into `sigma` ([`NB`]). Bark of rms height `bark` (m)
/// scales each row by the Kirchhoff coherence factor `exp(-2 (k bark sin(phi / 2))^2)`,
/// `2 bark sin(phi / 2)` being the rms path difference of a reflection off the bark
/// through scattering angle `phi`.
#[thermite::dispatch(D, outline)]
fn class_rows<D>(class: usize, minphase: bool, bark: f64, re: &mut [f32], im: &mut [f32], sigma: &mut [f64])
where
    D: FloatVector<Element = f64> + SpecialMath,
{
    let l = D::LANES;
    let freqs = bin_freqs();
    // Zero-phase Butterworth: the squared magnitude of the bilinear 4th-order design.
    let weight: Vec<f64> = (0..NB)
        .map(|b| {
            if CUTOFF <= 0.0 {
                1.0
            } else {
                let w = (PI * b.min(N_FFT / 2) as f64 / N_FFT as f64).tan() / (PI * CUTOFF / FS).tan();
                1.0 / (1.0 + w.powi(8))
            }
        })
        .collect();

    let a = Forest::radius(class);
    let terms = series_terms(a);
    let mut coef_re = vec![0.0; terms * NB];
    let mut coef_im = vec![0.0; terms * NB];
    cylinder_terms::<D>(a, &freqs, terms, &mut coef_re, &mut coef_im);
    scattering_width(&freqs, terms, &coef_im, sigma);

    let mut fft = minphase.then(|| RealFft::<f64>::new(N_FFT));
    let mut cos_m = vec![0.0; terms];
    let (mut sr, mut si) = (vec![0.0f64; NB], vec![0.0f64; NB]);
    for j in 0..=ANGLES {
        // cos(m phi) by the Chebyshev recurrence.
        let phi = PI * j as f64 / ANGLES as f64;
        let cphi = phi.cos();
        let rough = D::splat(core::f64::consts::TAU / C * bark * (0.5 * phi).sin());
        cos_m[0] = 1.0;
        cos_m[1] = cphi;
        for m in 2..terms {
            cos_m[m] = 2.0 * cphi * cos_m[m - 1] - cos_m[m - 2];
        }
        for c in (0..NB).step_by(l) {
            let (mut accr, mut acci) = (D::ZERO, D::ZERO);
            for (m, &cm) in cos_m.iter().enumerate() {
                let cm = D::splat(cm);
                accr = D::from_slice(&coef_re[m * NB + c..]).mul_adde(cm, accr);
                acci = D::from_slice(&coef_im[m * NB + c..]).mul_adde(cm, acci);
            }
            let e = D::from_slice(&freqs[c..]) * rough;
            let w = D::from_slice(&weight[c..]) * (e * e * D::splat(-2.0)).exp();
            (accr * w).copy_to_slice(&mut sr[c..]);
            (acci * w).copy_to_slice(&mut si[c..]);
        }
        // A real DFT: no DC, a real Nyquist bin (its magnitude), nothing past it.
        sr[0] = 0.0;
        si[0] = 0.0;
        sr[BINS - 1] = sr[BINS - 1].hypot(si[BINS - 1]);
        si[BINS - 1] = 0.0;
        sr[BINS..].fill(0.0);
        si[BINS..].fill(0.0);
        if let Some(fft) = &mut fft {
            minimum_phase(fft, &mut sr, &mut si);
        }
        for (o, &v) in re[j * NB..][..NB].iter_mut().zip(&sr) {
            *o = v as f32;
        }
        for (o, &v) in im[j * NB..][..NB].iter_mut().zip(&si) {
            *o = v as f32;
        }
    }
}

/// The leg table, one thread per class.
#[inline(always)]
fn leg_table<D>(minphase: bool, bark: f64) -> LegTable
where
    D: FloatVector<Element = f64> + SpecialMath,
{
    let mut table = LegTable {
        re: vec![0.0; RADIUS_CLASSES * CLASS_LEN],
        im: vec![0.0; RADIUS_CLASSES * CLASS_LEN],
        sigma: vec![0.0; RADIUS_CLASSES * NB],
    };
    std::thread::scope(|s| {
        let rows = table.re.chunks_mut(CLASS_LEN).zip(table.im.chunks_mut(CLASS_LEN));
        for (class, ((re, im), sigma)) in rows.zip(table.sigma.chunks_mut(NB)).enumerate() {
            s.spawn(move || class_rows::<D>(class, minphase, bark, re, im, sigma));
        }
    });
    table
}

/// Foldy's coherent extinction of `forest` in nepers of amplitude per meter, per bin:
/// half the summed scattering width per unit area (a rigid scatterer absorbs nothing,
/// so its extinction is its scattering). The trunks, plus `brush` stems per square
/// meter of scattering width `stem` (m) per bin.
fn extinction(forest: &Forest, table: &LegTable, brush: f64, stem: &[f64]) -> Vec<f32> {
    let area = (2.0 * HALF_WIDTH).powi(2);
    let mut kappa: Vec<f64> = stem.iter().map(|s| brush * s).collect();
    for &class in &forest.class {
        for (k, s) in kappa.iter_mut().zip(&table.sigma[class * NB..][..NB]) {
            *k += s / area;
        }
    }
    kappa.iter().map(|k| (0.5 * k) as f32).collect()
}

type Cx = Complex<f64>;

const fn cx(re: f64, im: f64) -> Cx {
    Complex { re, im }
}

/// The forest floor's spherical-wave reflection coefficient at frequency `f` (Hz) for
/// a path of horizontal length `l` (m), in the `$e^{-i\omega t}$` convention.
///
/// Delany-Bazley impedance `$Z = 1 + 0.0571 X^{-0.754} + 0.087 i X^{-0.732}$` with `$X =
/// \rho_0 f / \sigma$`, locally reacting, so admittance `$\beta = 1/Z$`, plane-wave
/// coefficient `$R_p = (\sin\psi - \beta) / (\sin\psi + \beta)$` at grazing angle
/// `$\psi$`, and the spherical-wave `$Q = R_p + (1 - R_p) F(w)$` with boundary loss
/// factor `$F(w) = 1 + i\sqrt{\pi}\, w\, \mathrm{w}(w)$` (`$\mathrm{w}$` the Faddeeva
/// function) at numerical distance `$w = \frac{1 + i}{2} \sqrt{k R_2} (\sin\psi +
/// \beta)$`, `$R_2$` the image path length (Attenborough, Li and Horoshenkov, _Predicting
/// Outdoor Sound_, 2007, ch. 2-3).
fn ground_q(f: f64, l: f64) -> Cx {
    let h = SOURCE_HEIGHT + EAR_HEIGHT;
    let r2 = l.hypot(h);
    let sin_psi = cx(h / r2, 0.0);
    let x = AIR_DENSITY * f / FLOW_RESISTIVITY;
    let z = cx(1.0 + 0.0571 * x.powf(-0.754), 0.087 * x.powf(-0.732));
    let beta = cx(1.0, 0.0) / z;
    let rp = (sin_psi - beta) / (sin_psi + beta);
    let k = core::f64::consts::TAU * f / C;
    let w = cx(0.5, 0.5) * (sin_psi + beta) * cx((k * r2).sqrt(), 0.0);
    let ww = Complex::new(Vector::<f64>::splat(w.re), Vector::splat(w.im)).faddeeva_w();
    let ww = cx(ww.re.extract::<0>(), ww.im.extract::<0>());
    let fw = cx(1.0, 0.0) + cx(0.0, PI.sqrt()) * w * ww;
    rp + (cx(1.0, 0.0) - rp) * fw
}

/// The ground reflection by horizontal path length, `[length][bin]`, in this file's
/// `$e^{+i\omega t}$` convention (the conjugate of [`ground_q`]).
struct GroundTable {
    re: Vec<f32>,
    im: Vec<f32>,
}

impl GroundTable {
    /// The table for a floor of rms roughness height `roughness` (m), which scales `Q`
    /// by the Kirchhoff coherence factor `exp(-2 (k roughness sin(psi))^2)`.
    fn new(roughness: f64) -> Self {
        let (mut re, mut im) = (vec![0.0; GROUND_LENGTHS * NB], vec![0.0; GROUND_LENGTHS * NB]);
        let h = SOURCE_HEIGHT + EAR_HEIGHT;
        for i in 0..GROUND_LENGTHS {
            let l = GROUND_MIN * (GROUND_MAX / GROUND_MIN).powf(i as f64 / (GROUND_LENGTHS - 1) as f64);
            let sin_psi = h / l.hypot(h);
            // DC reflects whole: the floor is rigid in the limit.
            re[i * NB] = 1.0;
            for b in 1..BINS {
                let f = b as f64 * FS / N_FFT as f64;
                let e = core::f64::consts::TAU * f / C * roughness * sin_psi;
                let q = ground_q(f, l) * cx((-2.0 * e * e).exp(), 0.0);
                re[i * NB + b] = q.re as f32;
                im[i * NB + b] = -q.im as f32;
            }
        }
        Self { re, im }
    }

    /// The rows bracketing horizontal length `l` and the upper row's weight.
    fn lookup(&self, l: f64) -> Lerp {
        let s = ((l / GROUND_MIN).ln() / (GROUND_MAX / GROUND_MIN).ln() * (GROUND_LENGTHS - 1) as f64)
            .clamp(0.0, (GROUND_LENGTHS - 1) as f64);
        let j = (s as usize).min(GROUND_LENGTHS - 2);
        Lerp {
            lo: j * NB,
            hi: (j + 1) * NB,
            t: (s - j as f64) as f32,
        }
    }
}

/// `out = a * leg`, complex, the leg interpolated from `table`.
#[inline(always)]
fn mul_leg<F: FloatVector<Element = f32>>(a: (&[f32], &[f32]), table: &LegTable, leg: &Lerp, out: (&mut [f32], &mut [f32])) {
    let t = F::splat(leg.t);
    let (lo_r, lo_i) = (&table.re[leg.lo..][..NB], &table.im[leg.lo..][..NB]);
    let (hi_r, hi_i) = (&table.re[leg.hi..][..NB], &table.im[leg.hi..][..NB]);
    for c in (0..NB).step_by(F::LANES) {
        let (lr, li) = (F::from_slice(&lo_r[c..]), F::from_slice(&lo_i[c..]));
        let br = (F::from_slice(&hi_r[c..]) - lr).mul_adde(t, lr);
        let bi = (F::from_slice(&hi_i[c..]) - li).mul_adde(t, li);
        let (ar, ai) = (F::from_slice(&a.0[c..]), F::from_slice(&a.1[c..]));
        ar.mul_adde(br, -(ai * bi)).copy_to_slice(&mut out.0[c..]);
        ar.mul_adde(bi, ai * br).copy_to_slice(&mut out.1[c..]);
    }
}

/// Depth-first walk over the paths, summing each into both ears' responses.
struct Walk<'a> {
    forest: &'a Forest,
    table: &'a LegTable,
    /// Air absorption by path length, if on.
    air: Option<&'a AirTable<AIR_SECTIONS>>,
    /// Extinction by the trunks per bin (nepers per meter), if on.
    extinction: Option<&'a [f32]>,
    /// The ground reflection, if on.
    ground: Option<&'a GroundTable>,
    /// Bin indices `0..NB` as floats, for the ground image's delay.
    bin_index: Vec<f32>,
    bounces: usize,
    spreading: f64,
    /// Spreading per segment rather than over the whole path length.
    per_segment: bool,
    fft: RealFft<f32>,
    /// Leg products of the scatterings before the current tree, one per depth. The
    /// first is flat.
    products: Vec<(Vec<f32>, Vec<f32>)>,
    path: (Vec<f32>, Vec<f32>),
    time: Vec<f32>,
    /// `z^-1 = e^{-i w}` per bin, for the air filter's response.
    delay_re: Vec<f32>,
    delay_im: Vec<f32>,
    ears: [Vec<f32>; 2],
    /// Samples from the source to the nearer ear.
    reference: f64,
    paths: usize,
}

/// A path on the walk's stack: it ends at tree `cur` after `prev`, `distance` meters
/// long with spreading loss `spread` so far, and `next` is the next tree to extend it by.
struct Frame {
    prev: usize,
    cur: usize,
    distance: f64,
    spread: f64,
    next: usize,
}

impl<'a> Walk<'a> {
    fn new(
        forest: &'a Forest,
        table: &'a LegTable,
        air: Option<&'a AirTable<AIR_SECTIONS>>,
        extinction: Option<&'a [f32]>,
        ground: Option<&'a GroundTable>,
        options: &Options,
    ) -> Self {
        let mut ones = (vec![0.0; NB], vec![0.0; NB]);
        ones.0[..BINS].fill(1.0);
        let mut products = vec![ones];
        products.resize(options.bounces, (vec![0.0; NB], vec![0.0; NB]));
        let w = |b: usize| core::f64::consts::TAU * b.min(N_FFT / 2) as f64 / N_FFT as f64;
        let direct = forest.distance(SOURCE, forest.ear(0)).min(forest.distance(SOURCE, forest.ear(1)));
        Self {
            forest,
            table,
            air,
            extinction,
            ground,
            bin_index: (0..NB).map(|b| b as f32).collect(),
            bounces: options.bounces,
            spreading: options.spreading,
            per_segment: !options.original_spreading,
            fft: RealFft::new(N_FFT),
            products,
            path: (vec![0.0; NB], vec![0.0; NB]),
            time: vec![0.0; N_FFT],
            delay_re: (0..NB).map(|b| w(b).cos() as f32).collect(),
            delay_im: (0..NB).map(|b| -w(b).sin() as f32).collect(),
            ears: [Vec::new(), Vec::new()],
            reference: (direct / C * FS).round(),
            paths: 0,
        }
    }

    /// The leg `prev -> tree cur -> next`.
    #[inline(always)]
    fn leg(&self, prev: usize, cur: usize, next: usize) -> Lerp {
        self.table
            .lookup(self.forest.class[cur - 1], self.forest.cos_angle(prev, cur, next))
    }

    /// The spreading loss of one segment `s` meters long (segments under `D0`, in the
    /// near field, take none), or 1 under the original's whole-path spreading.
    #[inline(always)]
    fn segment(&self, s: f64) -> f64 {
        if self.per_segment {
            (D0 / s.max(D0)).powf(self.spreading)
        } else {
            1.0
        }
    }

    /// Adds the arrival of a path `distance` meters long in `segments` segments, with the
    /// response in `path` and per-segment spreading `spread`, to `ear`: plus its ground
    /// image, through the air filter and the trunks' extinction for that distance.
    #[inline(always)]
    fn arrive<F: FloatVector<Element = f32> + TranscendentalMath>(
        &mut self,
        ear: usize,
        distance: f64,
        segments: usize,
        spread: f64,
    ) {
        if let Some(ground) = self.ground {
            // The image path: the same route with the source mirrored below the floor,
            // so the whole height H = hs + hr is climbed instead of hr - hs. Its extra
            // delay is exact (a linear phase) and its extra spreading is per segment,
            // each one longer by R2 / R1.
            let r1 = distance.hypot(EAR_HEIGHT - SOURCE_HEIGHT);
            let r2 = distance.hypot(EAR_HEIGHT + SOURCE_HEIGHT);
            let n = if self.per_segment { segments as f64 } else { 1.0 };
            let r = F::splat((r1 / r2).powf(self.spreading * n) as f32);
            let w = F::splat((-core::f64::consts::TAU * (r2 - r1) / C * FS / N_FFT as f64) as f32);
            let q = ground.lookup(distance);
            let t = F::splat(q.t);
            let (lo_r, lo_i) = (&ground.re[q.lo..][..NB], &ground.im[q.lo..][..NB]);
            let (hi_r, hi_i) = (&ground.re[q.hi..][..NB], &ground.im[q.hi..][..NB]);
            for k in (0..NB).step_by(F::LANES) {
                let (lr, li) = (F::from_slice(&lo_r[k..]), F::from_slice(&lo_i[k..]));
                let qr = (F::from_slice(&hi_r[k..]) - lr).mul_adde(t, lr) * r;
                let qi = (F::from_slice(&hi_i[k..]) - li).mul_adde(t, li) * r;
                let (s, c) = (F::from_slice(&self.bin_index[k..]) * w).sin_cos();
                // 1 + r Q e^{-i w tau}
                let gr = qr.mul_adde(c, -(qi * s)) + F::ONE;
                let gi = qr.mul_adde(s, qi * c);
                let (yr, yi) = (F::from_slice(&self.path.0[k..]), F::from_slice(&self.path.1[k..]));
                yr.mul_adde(gr, -(yi * gi)).copy_to_slice(&mut self.path.0[k..]);
                yr.mul_adde(gi, yi * gr).copy_to_slice(&mut self.path.1[k..]);
            }
        }
        if let Some(kappa) = self.extinction {
            let d = F::splat(-distance as f32);
            for k in (0..NB).step_by(F::LANES) {
                let g = (F::from_slice(&kappa[k..]) * d).exp();
                (F::from_slice(&self.path.0[k..]) * g).copy_to_slice(&mut self.path.0[k..]);
                (F::from_slice(&self.path.1[k..]) * g).copy_to_slice(&mut self.path.1[k..]);
            }
        }
        if let Some(air) = self.air {
            // [(b0 + b1 z^-1) / (1 - p z^-1)]^N on the unit circle.
            let c = air.coefs_scalar(distance);
            let (p, b0) = (F::splat(c.p as f32), F::splat(c.b0 as f32));
            let b1 = F::splat((1.0 - c.p - c.b0) as f32);
            for k in (0..NB).step_by(F::LANES) {
                let (zr, zi) = (F::from_slice(&self.delay_re[k..]), F::from_slice(&self.delay_im[k..]));
                let (nr, ni) = (b1.mul_adde(zr, b0), b1 * zi);
                let (dr, di) = ((-p).mul_adde(zr, F::ONE), -(p * zi));
                let inv = F::ONE / dr.mul_adde(dr, di * di);
                let hr = nr.mul_adde(dr, ni * di) * inv;
                let hi = ni.mul_adde(dr, -(nr * di)) * inv;
                let (mut yr, mut yi) = (F::from_slice(&self.path.0[k..]), F::from_slice(&self.path.1[k..]));
                for _ in 0..AIR_SECTIONS {
                    (yr, yi) = (yr.mul_adde(hr, -(yi * hi)), yr.mul_adde(hi, yi * hr));
                }
                yr.copy_to_slice(&mut self.path.0[k..]);
                yi.copy_to_slice(&mut self.path.1[k..]);
            }
        }
        self.fft.inverse(&self.path.0[..BINS], &self.path.1[..BINS], &mut self.time);

        let delay = ((distance / C * FS).round() - self.reference) as usize;
        let spread = if self.per_segment {
            spread
        } else {
            (D0 / distance).powf(self.spreading)
        };
        let gain = G0 * spread / N_FFT as f64;
        let out = &mut self.ears[ear];
        if out.len() < delay + N_FFT {
            out.resize((delay + N_FFT).next_multiple_of(16), 0.0);
        }
        // The impulse rotated right by PRE, so its pre-echo leads the arrival.
        let g = F::splat(gain as f32);
        let out = &mut out[delay..][..N_FFT];
        let (pre, post) = out.split_at_mut(PRE);
        let (tail, head) = self.time.split_at(N_FFT - PRE);
        add_scaled(pre, head, g);
        add_scaled(post, tail, g);
    }

    /// Ends the path in `frame` (`depth` trees, the leg product before its last tree in
    /// `products[depth - 1]`) at both ears.
    #[inline(always)]
    fn emit<F: FloatVector<Element = f32> + TranscendentalMath>(&mut self, depth: usize, frame: &Frame) {
        for ear in 0..2 {
            let end = self.forest.ear(ear);
            let leg = self.leg(frame.prev, frame.cur, end);
            let (pr, pi) = &self.products[depth - 1];
            mul_leg::<F>((pr, pi), self.table, &leg, (&mut self.path.0, &mut self.path.1));
            let last = self.forest.distance(frame.cur, end);
            self.arrive::<F>(ear, frame.distance + last, depth + 1, frame.spread * self.segment(last));
            self.paths += 1;
        }
    }

    /// The direct sound at `ear`: a flat response.
    #[inline(always)]
    fn direct<F: FloatVector<Element = f32> + TranscendentalMath>(&mut self, ear: usize) {
        let (ones_r, ones_i) = &self.products[0];
        self.path.0.copy_from_slice(ones_r);
        self.path.1.copy_from_slice(ones_i);
        let d = self.forest.distance(SOURCE, self.forest.ear(ear));
        self.arrive::<F>(ear, d, 1, self.segment(d));
    }

    /// Every path whose first tree is `first`, depth first: each path extends its
    /// prefix's leg product by one leg.
    #[inline(always)]
    fn walk<F: FloatVector<Element = f32> + TranscendentalMath>(&mut self, first: usize) {
        let d = self.forest.distance(SOURCE, first);
        let root = Frame {
            prev: SOURCE,
            cur: first,
            distance: d,
            spread: self.segment(d),
            next: 1,
        };
        self.emit::<F>(1, &root);
        let mut stack = vec![root];
        loop {
            let depth = stack.len();
            let Some(top) = stack.last_mut() else { break };
            if depth == self.bounces || top.next > self.forest.trees {
                stack.pop();
                continue;
            }
            let next = top.next;
            top.next += 1;
            if next == top.cur {
                continue;
            }
            let s = self.forest.distance(top.cur, next);
            let frame = Frame {
                prev: top.cur,
                cur: next,
                distance: top.distance + s,
                spread: top.spread * self.segment(s),
                next: 1,
            };
            let leg = self.leg(top.prev, top.cur, next);
            let (done, rest) = self.products.split_at_mut(depth);
            let (pr, pi) = &done[depth - 1];
            let (nr, ni) = &mut rest[0];
            mul_leg::<F>((pr, pi), self.table, &leg, (nr, ni));
            self.emit::<F>(depth + 1, &frame);
            stack.push(frame);
        }
    }
}

/// `out += g * x`, a whole number of vectors long.
#[inline(always)]
fn add_scaled<F: FloatVector<Element = f32>>(out: &mut [f32], x: &[f32], g: F) {
    for c in (0..out.len()).step_by(F::LANES) {
        F::from_slice(&x[c..])
            .mul_adde(g, F::from_slice(&out[c..]))
            .copy_to_slice(&mut out[c..]);
    }
}

/// The paths of every `parts`-th first tree from `part`, plus the direct sound on part 0.
#[thermite::dispatch(F, outline)]
fn walk_part<F: FloatVector<Element = f32> + TranscendentalMath>(walk: &mut Walk, part: usize, parts: usize) {
    if part == 0 {
        for ear in 0..2 {
            walk.direct::<F>(ear);
        }
    }
    for first in (1 + part..=walk.forest.trees).step_by(parts) {
        walk.walk::<F>(first);
    }
}

/// Writes `left` / `right` as a stereo float WAV, normalized to a -1 dBFS peak.
fn write(dir: &Path, name: &str, left: &[f32], right: &[f32]) -> Result<(), hound::Error> {
    let spec = hound::WavSpec {
        channels: 2,
        sample_rate: RATE,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let peak = left.iter().chain(right).fold(0.0f32, |m, s| m.max(s.abs()));
    let gain = if peak > 0.0 {
        10f32.powf(-1.0 / 20.0) / peak
    } else {
        1.0
    };
    let path = dir.join(name);
    let mut w = hound::WavWriter::create(&path, spec)?;
    for (l, r) in left.iter().zip(right) {
        w.write_sample(l * gain)?;
        w.write_sample(r * gain)?;
    }
    w.finalize()?;
    println!("wrote {}", path.display());
    Ok(())
}

/// The forest's response on `D` (`f64`, bins in lanes), then a strum through it on `F`.
#[thermite::dispatch(D)]
fn run<D, F>(forest: &Forest, options: Options, dir: &Path) -> Result<(), hound::Error>
where
    D: FloatVector<Element = f64> + SpecialMath,
    F: FloatVectorWithBits<Element = f32> + TranscendentalMathWithPolicy,
    <F::Bits as GenericVector>::Element: NumCast,
    F::Bits: VectorIndices<F>,
{
    let start = Instant::now();
    let table = leg_table::<D>(options.minphase, options.bark);
    let air = options
        .air
        .then(|| AirTable::<AIR_SECTIONS>::new(FS, TEMP_C, HUMIDITY, KPA));
    let kappa = extinction(forest, &table, options.brush, &cylinder_width::<D>(STEM_RADIUS));
    let ground = options.ground.then(|| GroundTable::new(options.ground_roughness));
    let setup = start.elapsed();
    let db_per_100m = |hz: f64| {
        let b = (hz * N_FFT as f64 / FS).round() as usize;
        20.0 * core::f64::consts::LOG10_E * kappa[b] as f64 * 100.0
    };
    println!(
        "extinction (trunks and brush){}: {:.1} / {:.1} / {:.1} dB per 100 m at 250 Hz / 1 kHz / 8 kHz",
        if options.extinction { "" } else { " (off)" },
        db_per_100m(250.0),
        db_per_100m(1000.0),
        db_per_100m(8000.0)
    );

    // Strided first trees per thread, each summing into its own responses.
    let parts = std::thread::available_parallelism().map_or(1, |n| n.get());
    let (table, air) = (&table, air.as_ref());
    let kappa = options.extinction.then_some(&kappa[..]);
    let ground = ground.as_ref();
    let options = &options;
    let results: Vec<([Vec<f32>; 2], usize)> = std::thread::scope(|s| {
        let workers: Vec<_> = (0..parts)
            .map(|part| {
                s.spawn(move || {
                    let mut walk = Walk::new(forest, table, air, kappa, ground, options);
                    walk_part::<F>(&mut walk, part, parts);
                    (walk.ears, walk.paths)
                })
            })
            .collect();
        workers.into_iter().map(|w| w.join().expect("worker panicked")).collect()
    });
    let len = results.iter().flat_map(|(e, _)| e.iter().map(Vec::len)).max().unwrap_or(0);
    let (mut left, mut right) = (vec![0.0f32; len], vec![0.0f32; len]);
    let mut paths = 0;
    for ([l, r], n) in &results {
        add_scaled(&mut left[..l.len()], l, F::ONE);
        add_scaled(&mut right[..r.len()], r, F::ONE);
        paths += n;
    }
    println!(
        "{paths} arrivals in {:.2?} on {parts} threads ({:.2?} of it for the leg table and air fit)",
        start.elapsed(),
        setup
    );

    // Drop the pre-echo ahead of the direct sound.
    let ir: [Vec<f32>; 2] = [left[PRE..].to_vec(), right[PRE..].to_vec()];
    println!("response length {:.2} s", ir[0].len() as f64 / FS);
    write(dir, "forest_ir.wav", &ir[0], &ir[1])?;

    // The strum at the source. The convolver's one-block lag is trimmed off the front.
    let strum = Strum::<f32>::g_major();
    let mut dry = vec![0.0f32; strum.len(RATE) + ir[0].len() + BLOCK];
    let mut buf = vec![0.0f32; strum_buffer_len::<F>(&strum, RATE)];
    render_strum::<F>(&strum, RATE, &mut buf, &mut dry);
    let frames: Vec<f32> = ir[0].iter().zip(&ir[1]).flat_map(|(&l, &r)| [l, r]).collect();
    let mut conv = OwnedBlock::new(Upols::<F, _>::with_real_fft(BLOCK, ir[0].len(), 2));
    let (node, cbuf) = conv.parts();
    node.set_ir_frames(cbuf, &frames);
    let mut out = vec![0.0f32; dry.len() * 2];
    conv.process(&dry, &mut out);
    let lag = conv.latency();
    let l: Vec<f32> = out.iter().step_by(2).skip(lag).copied().collect();
    let r: Vec<f32> = out.iter().skip(1).step_by(2).skip(lag).copied().collect();
    write(dir, "forest_strum.wav", &l, &r)
}
