//! Filtered velvet noise ([`Fvn`](crate::reverb::velvet::fvn::Fvn)) fitted to a measured
//! response through its per-band decay fits, instead of to the raw samples
//! ([`fvn::fit`](crate::reverb::velvet::fvn::fit)).
//!
//! Each segment's spectrum comes from the octave fits' noise-free decays
//! ([`DecayFit::remaining_at`]): band energies over the segment, divided by each band
//! filter's noise bandwidth, give a power density at the band centres. Interpolated in
//! log frequency, its autocorrelation gives the segment's all-pole coloration by the
//! Levinson-Durbin recursion, and its integral the segment's energy. So the
//! measurement's noise floor is not reproduced, a band with two decays keeps both, and
//! segments can run past the end of the measurement.

use alloc::vec::Vec;
use core::f64::consts::{LN_2, SQRT_2, TAU};
use num_traits::NumCast;
use thermite::prelude::*;

use super::DecayFit;
use thermite_dsp::conv::Tap;
use crate::reverb::analysis::band_power;
use crate::reverb::geq::{OCTAVE_BANDS, active_bands, octave_centers};
use crate::reverb::velvet::fvn::FvnDesign;
use crate::reverb::velvet::{pulse_count, velvet};

/// Points of the power density grid, 0 to `fs / 2`.
const GRID: usize = 1024;

/// Power density of a band without a fit, relative to the loudest band's (-60 dB).
const MISSING: f64 = 1e-6;

/// Each octave band filter's noise bandwidth `int |H_b|^2 df` in Hz (as
/// [`band`](crate::reverb::analysis::band) filters), on a log grid of 64 points per
/// octave four octaves either side of the centre.
fn noise_bandwidths(sample_rate: f64) -> [f64; OCTAVE_BANDS] {
    const PER_OCTAVE: usize = 64;
    let mut out = [0.0; OCTAVE_BANDS];
    for (b, fc) in octave_centers::<f64>().into_iter().enumerate() {
        let (lo, hi) = (fc / SQRT_2, fc * SQRT_2);
        let (f0, f1) = (fc / 16.0, (fc * 16.0).min(0.5 * sample_rate));
        if f1 <= f0 {
            continue;
        }
        let n = ((f1 / f0).scalar_log2() * PER_OCTAVE as f64) as usize + 2;
        let step = (f1 / f0).scalar_ln() / (n - 1) as f64;
        let mut sum = 0.0;
        for k in 0..n {
            let f = f0 * (step * k as f64).scalar_exp();
            let w = if k == 0 || k == n - 1 { 0.5 } else { 1.0 };
            sum += w * band_power(sample_rate, lo, hi, 2, f) * f * step;
        }
        out[b] = sum;
    }
    out
}

/// Fits `C` filtered velvet segments with coloration order `P` from sample `start` to
/// `end` of the measured response's timeline (`end` may lie past the measurement, where the
/// fits' decays continue). `bands` are octave fits of that response
/// ([`fit_octave_decays`](super::fit_octave_decays)), absent bands taken 60 dB under the
/// loudest. Segment durations grow by 1.25x. The pulse density runs linearly from
/// `density[0]` to `density[1]` pulses per second. Pulses in the first `fade` samples
/// are faded in by `sin(pi t / (2 fade))`, the complement of a cosine fade-out of the
/// measured head. Tap delays are in the response's timeline (the first at or after
/// `start`).
///
/// # Panics
///
/// If `start >= end`, or `C` is over 64.
#[allow(clippy::too_many_arguments)]
pub fn fit_velvet<E: FloatElement + NumCast, const C: usize, const P: usize>(
    bands: &[Option<DecayFit>; OCTAVE_BANDS],
    sample_rate: f64,
    start: usize,
    end: usize,
    density: [f64; 2],
    fade: usize,
    seed: u64,
) -> FvnDesign<E, C, P> {
    assert!(start < end, "start before end");
    assert!(C <= 64, "at most 64 segments");
    let cast = |v: f64| -> E { <E as NumCast>::from(v).expect("finite") };
    let span = (end - start) as f64;
    let mut total = 0.0;
    let mut w = 1.0;
    for _ in 0..C {
        total += w;
        w *= 1.25;
    }
    let mut bounds = [start; 65];
    let (mut acc, mut w) = (0.0, 1.0);
    for s in 0..C {
        acc += w;
        w *= 1.25;
        bounds[s + 1] = start + ((span * acc / total) as usize).min(end - start);
    }
    bounds[C] = end;

    let fc = octave_centers::<f64>();
    let active = active_bands::<f64>(sample_rate as u32);
    let bw = noise_bandwidths(sample_rate);
    let df = 0.5 * sample_rate / (GRID - 1) as f64;

    let mut design = FvnDesign {
        taps: core::array::from_fn(|_| Vec::new()),
        coefs: [[E::ZERO; P]; C],
        gains: [E::ZERO; C],
    };
    for s in 0..C {
        let (b0, b1) = (bounds[s], bounds[s + 1]);
        if b1 <= b0 {
            continue;
        }
        // Power density at the band centres, ln, from the decays over the segment.
        let mut ln_density = [f64::NEG_INFINITY; OCTAVE_BANDS];
        let mut loudest = f64::NEG_INFINITY;
        for b in 0..active {
            if let Some(f) = &bands[b] {
                let e = f.remaining_at(b0) - f.remaining_at(b1);
                if e > 0.0 && bw[b] > 0.0 {
                    ln_density[b] = (e / bw[b]).scalar_ln();
                    loudest = loudest.max(ln_density[b]);
                }
            }
        }
        if !loudest.is_finite() {
            continue;
        }
        for v in ln_density.iter_mut().take(active) {
            if !v.is_finite() {
                *v = loudest + MISSING.scalar_ln();
            }
        }
        // Interpolated in log2 frequency between centres, held outside them.
        let at = |f: f64| -> f64 {
            if f <= fc[0] {
                return ln_density[0].scalar_exp();
            }
            let x = (f / fc[0]).scalar_ln() / LN_2;
            let i = x.floor() as usize;
            if i + 1 >= active {
                return ln_density[active - 1].scalar_exp();
            }
            let t = x - i as f64;
            (ln_density[i] * (1.0 - t) + ln_density[i + 1] * t).scalar_exp()
        };
        let mut r = [0.0; 65];
        for i in 0..GRID {
            let f = i as f64 * df;
            let w = if i == 0 || i == GRID - 1 { 0.5 } else { 1.0 };
            let p = w * at(f) * df;
            for (k, rk) in r.iter_mut().enumerate().take(P + 1) {
                *rk += p * (TAU * f * k as f64 / sample_rate).scalar_cos();
            }
        }
        let a = thermite_dsp::lpc::levinson::<f64, P>(&r).a;
        let energy = r[0];

        // Velvet pulses over the segment, density at its middle.
        let mid = ((b0 + b1) / 2 - start) as f64 / span;
        let td = (sample_rate / (density[0] + (density[1] - density[0]) * mid)).max(1.0);
        let mut taps = alloc::vec![Tap { delay: 0, gain: 0.0f64 }; pulse_count(td, b1 - b0)];
        let n = velvet(td, b1 - b0, 1.0, seed.wrapping_add(s as u64 * 0x5851_F42D), &mut taps);
        taps.truncate(n);
        // Within the segment the pulses follow the decays' summed energy per sample
        // (broadband), so the segment decays instead of stepping, while the coloration and
        // the band balance stay the segment's.
        let shape = |t: usize| -> f64 {
            let mut d = 0.0;
            for f in bands.iter().take(active).flatten() {
                d += f.density_at(t);
            }
            d
        };
        let reference = shape(b0);
        let mut x = alloc::vec![0.0f64; b1 - b0];
        for t in &mut taps {
            let d = shape(b0 + t.delay as usize);
            let env = if reference > 0.0 { (d / reference).scalar_sqrt() } else { 1.0 };
            t.gain = t.gain.signum() * env;
            x[t.delay as usize] = t.gain;
        }
        // Energy of the shaped pulses through 1 / A(z) over the segment.
        let (mut synth, mut past) = (0.0, [0.0f64; P]);
        for &v in &x {
            let mut y = v;
            for q in 0..P {
                y -= a[q] * past[q];
            }
            for q in (1..P).rev() {
                past[q] = past[q - 1];
            }
            if P > 0 {
                past[0] = y;
            }
            synth += y * y;
        }
        let gain = if synth > 0.0 { (energy / synth).scalar_sqrt() } else { 0.0 };
        design.taps[s] = taps
            .iter()
            .map(|t| {
                let d = b0 + t.delay as usize;
                let ramp = if d < start + fade {
                    (0.25 * TAU * (d - start) as f64 / fade as f64).scalar_sin()
                } else {
                    1.0
                };
                Tap {
                    delay: d as u32,
                    gain: cast(t.gain * ramp),
                }
            })
            .collect();
        for q in 0..P {
            design.coefs[s][q] = cast(a[q]);
        }
        design.gains[s] = cast(gain);
    }
    design
}
