//! Crosstalk cancellation: playing binaural signals over two loudspeakers.
//!
//! Each ear hears both speakers. A symmetric canceller `C` (2 x 2 filters, speaker
//! from ear signal) pre-mixes the binaural pair so the crosstalk paths cancel. Both
//! designs here cancel only the interaural transfer function `ITF = contra / ipsi`
//! (the ipsilateral path is left to the listener's own ears, as in normal stereo), so
//! `C = 1 / (1 - ITF^2) [[1, -ITF], [-ITF, 1]]` inverts `[[1, ITF], [ITF, 1]]`:
//! - [`crosstalk_filters`]: the ITF measured from HRIRs of the speaker directions
//!   (magnitude smoothed, delay kept, regularized and gain-limited).
//! - [`race_filters`]: RACE, the ITF modelled as a gain and a pure delay, in a band.
//!
//! Run the result with [`MimoUpols`](thermite_dsp::conv::MimoUpols) (2 inputs, 2 outputs).

use alloc::vec;
use alloc::vec::Vec;

use thermite::math::ScalarMath;

use thermite_dsp::conv::FftBackend;

/// Settings of [`crosstalk_filters`]. [`Default`] is `beta` 0.05, 10 dB gain limit,
/// ITF cap 0.95, fade from 12 kHz.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrosstalkParams {
    /// Tikhonov term in `conj(d) / (|d|^2 + beta)`, `d = 1 - ITF^2`.
    pub beta: f64,
    /// Limit on the canceller's direct gain `|1 / (1 - ITF^2)|`, dB.
    pub max_gain_db: f64,
    /// Cap on the ITF magnitude.
    pub itf_max: f64,
    /// The ITF fades out linearly from `f_hi` to `1.25 f_hi` (Hz).
    pub f_hi: f64,
}

#[thermite::no_panic_all]
impl Default for CrosstalkParams {
    fn default() -> Self {
        Self {
            beta: 0.05,
            max_gain_db: 10.0,
            itf_max: 0.95,
            f_hi: 12_000.0,
        }
    }
}

/// A complex number.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cx {
    /// Real part.
    pub re: f64,
    /// Imaginary part.
    pub im: f64,
}

#[thermite::no_panic_all]
impl Cx {
    #[inline(always)]
    fn mul(self, o: Cx) -> Cx {
        Cx {
            re: self.re * o.re - self.im * o.im,
            im: self.re * o.im + self.im * o.re,
        }
    }
    #[inline(always)]
    fn scale(self, s: f64) -> Cx {
        Cx {
            re: self.re * s,
            im: self.im * s,
        }
    }
    #[inline(always)]
    fn norm2(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
}

/// Canceller spectra per bin: `(direct, cross)`, i.e. `C[0][0] = C[1][1] = direct`,
/// `C[0][1] = C[1][0] = cross`.
pub type CancellerSpectra = Vec<(Cx, Cx)>;

/// Spectrum of `x` (zero-padded to the transform) as complex bins. The transform must be
/// twice as long as `x`, so correlations of two responses do not wrap.
fn spectrum(fft: &mut impl FftBackend<f64>, x: &[f64]) -> Vec<Cx> {
    let n = fft.len();
    assert!(x.len() <= n / 2, "the FFT must be at least twice as long as the responses");
    let mut t = vec![0.0; n];
    t[..x.len()].copy_from_slice(x);
    let (mut re, mut im) = (vec![0.0; n / 2 + 1], vec![0.0; n / 2 + 1]);
    fft.forward(&t, &mut re, &mut im);
    re.into_iter().zip(im).map(|(re, im)| Cx { re, im }).collect()
}

/// Lag (samples) by which `contra` trails `ipsi`: the peak of their cross-correlation,
/// searched over `-n/2..n/2`.
fn interaural_lag(fft: &mut impl FftBackend<f64>, ipsi: &[Cx], contra: &[Cx]) -> isize {
    let n = fft.len();
    let (re, im): (Vec<f64>, Vec<f64>) = contra
        .iter()
        .zip(ipsi)
        .map(|(c, i)| c.mul(Cx { re: i.re, im: -i.im }))
        .map(|z| (z.re, z.im))
        .unzip();
    let mut xc = vec![0.0; n];
    fft.inverse(&re, &im, &mut xc);
    let mut best = 0usize;
    for k in 1..n {
        if xc[k] > xc[best] {
            best = k;
        }
    }
    if best >= n / 2 {
        best as isize - n as isize
    } else {
        best as isize
    }
}

/// Mean of `x` over bins within a twelfth of an octave of each bin's frequency (1/6
/// octave wide, bin 0 keeps its value), by prefix sums.
fn smooth_sixth_octave(x: &[f64]) -> Vec<f64> {
    let mut prefix = vec![0.0; x.len() + 1];
    for (k, v) in x.iter().enumerate() {
        prefix[k + 1] = prefix[k] + v;
    }
    let r = 2f64.scalar_powf(1.0 / 12.0);
    (0..x.len())
        .map(|k| {
            if k == 0 {
                return x[0];
            }
            let lo = ((k as f64 / r).ceil() as usize).min(x.len() - 1);
            let hi = ((k as f64 * r).floor() as usize).min(x.len() - 1);
            (prefix[hi + 1] - prefix[lo]) / (hi + 1 - lo) as f64
        })
        .collect()
}

/// The canceller spectra for speakers whose HRIRs are `left` (`[left ear, right ear]`
/// for the left speaker) and `right` (same for the right speaker), at sample rate
/// `rate`, on the bins of `fft`:
/// - ipsilateral and contralateral power, symmetrized over the two speakers and
///   1/6-octave smoothed. `|ITF| = sqrt(contra / ipsi)`, capped at `itf_max`.
/// - the interaural delay `tau` from the left speaker's cross-correlation, kept as the
///   ITF's phase `exp(-i w tau)`. The ITF fades out above `f_hi`.
/// - `g = conj(d) / (|d|^2 + beta)` with `d = 1 - ITF^2`, its magnitude clamped to
///   `max_gain_db`. `direct = g`, `cross = -ITF g`.
///
/// Returns the spectra and `tau`.
///
/// # Panics
///
/// If `fft` is shorter than twice the longest response.
pub fn crosstalk_spectra(
    fft: &mut impl FftBackend<f64>,
    left: [&[f64]; 2],
    right: [&[f64]; 2],
    rate: f64,
    params: &CrosstalkParams,
) -> (CancellerSpectra, isize) {
    let n = fft.len();
    let bins = n / 2 + 1;
    let ll = spectrum(fft, left[0]);
    let lr = spectrum(fft, left[1]);
    let rl = spectrum(fft, right[0]);
    let rr = spectrum(fft, right[1]);
    let ipsi: Vec<f64> = (0..bins).map(|k| 0.5 * (ll[k].norm2() + rr[k].norm2())).collect();
    let contra: Vec<f64> = (0..bins).map(|k| 0.5 * (lr[k].norm2() + rl[k].norm2())).collect();
    let (si, sc) = (smooth_sixth_octave(&ipsi), smooth_sixth_octave(&contra));
    let tau = interaural_lag(fft, &ll, &lr);
    let gmax = 10f64.scalar_powf(params.max_gain_db / 20.0);
    let out = (0..bins)
        .map(|k| {
            let f = k as f64 * rate / n as f64;
            let mag = (sc[k] / (si[k] + 1e-30)).scalar_sqrt().min(params.itf_max);
            let fade = ((params.f_hi * 1.25 - f) / (params.f_hi * 0.25)).clamp(0.0, 1.0);
            let (s, c) = (-2.0 * core::f64::consts::PI * f * tau as f64 / rate).scalar_sin_cos();
            let itf = Cx { re: c, im: s }.scale(mag * fade);
            let d = Cx {
                re: 1.0 - itf.mul(itf).re,
                im: -itf.mul(itf).im,
            };
            let mut g = Cx { re: d.re, im: -d.im }.scale(1.0 / (d.norm2() + params.beta));
            let gm = g.norm2().scalar_sqrt();
            if gm > gmax {
                g = g.scale(gmax / gm);
            }
            (g, itf.mul(g).scale(-1.0))
        })
        .collect();
    (out, tau)
}

/// RACE (Recursive Ambiophonic Crosstalk Elimination, Glasgal): the ITF is `z = gain exp(-i w tau)` with `tau` the measured
/// interaural lag of the left speaker's HRIRs, applied only in `f_lo..f_hi` through a
/// band weight `w` (octave-wide linear fades in log frequency): `direct = 1 - w + w /
/// (1 - z^2)`, `cross = -w z / (1 - z^2)`. Returns the spectra and `tau`.
///
/// # Panics
///
/// If `fft` is shorter than twice the longer response.
pub fn race_spectra(
    fft: &mut impl FftBackend<f64>,
    left: [&[f64]; 2],
    rate: f64,
    gain: f64,
    f_lo: f64,
    f_hi: f64,
) -> (CancellerSpectra, isize) {
    let n = fft.len();
    let ll = spectrum(fft, left[0]);
    let lr = spectrum(fft, left[1]);
    let tau = interaural_lag(fft, &ll, &lr);
    let out = (0..n / 2 + 1)
        .map(|k| {
            let f = k as f64 * rate / n as f64;
            let (s, c) = (-2.0 * core::f64::consts::PI * f * tau as f64 / rate).scalar_sin_cos();
            let z = Cx { re: c, im: s }.scale(gain);
            let z2 = z.mul(z);
            let d = Cx {
                re: 1.0 - z2.re,
                im: -z2.im,
            };
            let kk = Cx { re: d.re, im: -d.im }.scale(1.0 / d.norm2());
            let fp = f.max(1e-6);
            let w =
                ((fp / f_lo).scalar_log2() + 0.5).clamp(0.0, 1.0) * ((f_hi / fp).scalar_log2() + 0.5).clamp(0.0, 1.0);
            let direct = Cx {
                re: 1.0 - w + w * kk.re,
                im: w * kk.im,
            };
            (direct, z.mul(kk).scale(-w))
        })
        .collect();
    (out, tau)
}

/// FIRs from canceller spectra: `[direct, cross]`, each `fft.len()` taps, the inverse
/// transform rotated by half the length (a modelling delay of `fft.len() / 2` samples)
/// and Hann-windowed (`0.5 - 0.5 cos(2 pi t / (n - 1))`, as `numpy.hanning`). The 2 x 2
/// canceller is `[[direct, cross], [cross, direct]]` (speaker from ear signal).
pub fn canceller_firs(fft: &mut impl FftBackend<f64>, spectra: &[(Cx, Cx)]) -> [Vec<f64>; 2] {
    let n = fft.len();
    let mut out = [vec![0.0; n], vec![0.0; n]];
    let mut t = vec![0.0; n];
    for (which, o) in out.iter_mut().enumerate() {
        let (re, im): (Vec<f64>, Vec<f64>) = spectra
            .iter()
            .map(|s| if which == 0 { s.0 } else { s.1 })
            .map(|z| (z.re, z.im))
            .unzip();
        fft.inverse(&re, &im, &mut t);
        for i in 0..n {
            let w = 0.5 - 0.5 * (2.0 * core::f64::consts::PI * i as f64 / (n - 1) as f64).scalar_cos();
            o[i] = t[(i + n / 2) % n] / n as f64 * w;
        }
    }
    out
}

/// [`crosstalk_spectra`] as FIRs ([`canceller_firs`]): `[direct, cross]`.
///
/// # Panics
///
/// As [`crosstalk_spectra`].
pub fn crosstalk_filters(
    fft: &mut impl FftBackend<f64>,
    left: [&[f64]; 2],
    right: [&[f64]; 2],
    rate: f64,
    params: &CrosstalkParams,
) -> [Vec<f64>; 2] {
    let (spectra, _) = crosstalk_spectra(fft, left, right, rate, params);
    canceller_firs(fft, &spectra)
}

/// [`race_spectra`] as FIRs ([`canceller_firs`]): `[direct, cross]`.
///
/// # Panics
///
/// As [`race_spectra`].
pub fn race_filters(
    fft: &mut impl FftBackend<f64>,
    left: [&[f64]; 2],
    rate: f64,
    gain: f64,
    f_lo: f64,
    f_hi: f64,
) -> [Vec<f64>; 2] {
    let (spectra, _) = race_spectra(fft, left, rate, gain, f_lo, f_hi);
    canceller_firs(fft, &spectra)
}
