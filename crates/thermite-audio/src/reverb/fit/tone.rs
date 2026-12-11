//! Tone correction: the per-band gain that gives a reverb's tail the measured
//! response's spectrum from a chosen time on (Carpentier, Noisternig, Warusfel,
//! "Hybrid reverberation processor with perceptual control", DAFx 2014, eq. 3):
//!
//! ```math
//! C(f) = \frac{\mathrm{EDR}_h(t_{\mathrm{mix}}, f)}{\mathrm{EDR}_{\mathrm{FDN}}(t_{\mathrm{mix}}, f)}.
//! ```
//!
//! An FDN's absorption sets how fast each band decays, not how loud it is. This sets
//! the level. The energy decay relief (EDR, the energy remaining from a time on, per
//! frequency) is taken per octave as each band's measured energy from that time,
//! with the fitted noise floor removed and the fitted decay's continuation past the end
//! added ([`DecayFit::measured_remaining`]). Both responses go through the same band
//! filters, whose shapes cancel in the ratio. The gains are band energy gains. For an
//! [`OctaveEq`] on the reverb's output, [`octave_eq_for_band_gains`] turns them into
//! the equalizer's centre gains.

use core::f64::consts::SQRT_2;
use thermite::prelude::*;

use super::DecayFit;
use crate::reverb::analysis::band_power;
use crate::reverb::geq::{OCTAVE_BANDS, OctaveEq, active_bands, octave_centers};

/// Each band's power gain in dB through an [`OctaveEq`] with `gains_db`, as an octave
/// band filter ([`analysis::band`](crate::reverb::analysis::band)) sees it on a flat
/// spectrum: `10 log10(int |H_b|^2 |E|^2 df / int |H_b|^2 df)`, integrated on a log grid
/// (64 points per octave, four octaves either side of the centre). Bands from
/// [`active_bands`] up are 0.
pub fn octave_eq_band_gains_db(sample_rate: u32, gains_db: &[f64; OCTAVE_BANDS]) -> [f64; OCTAVE_BANDS] {
    const PER_OCTAVE: usize = 64;
    let fs = sample_rate as f64;
    let eq = OctaveEq::<Vector<f64>>::new(sample_rate, *gains_db);
    let mut out = [0.0; OCTAVE_BANDS];
    let bands = active_bands::<f64>(sample_rate);
    for (b, fc) in octave_centers::<f64>().into_iter().enumerate().take(bands) {
        let (lo, hi) = (fc / SQRT_2, fc * SQRT_2);
        let (f0, f1) = (fc / 16.0, (fc * 16.0).min(0.5 * fs));
        let n = ((f1 / f0).scalar_log2() * PER_OCTAVE as f64) as usize + 2;
        let step = (f1 / f0).scalar_ln() / (n - 1) as f64;
        let (mut num, mut den) = (0.0, 0.0);
        for k in 0..n {
            let f = f0 * (step * k as f64).scalar_exp();
            let w = band_power(fs, lo, hi, 2, f) * f;
            num += w * (eq.response_db(sample_rate, f).extract::<0>() * (0.1 * core::f64::consts::LN_10)).scalar_exp();
            den += w;
        }
        out[b] = 10.0 * (num / den).scalar_log10();
    }
    out
}

/// [`OctaveEq`] gains whose band power gains ([`octave_eq_band_gains_db`]) are
/// `band_db`: an equalizer set to gains `g` at the band centres passes a band's energy
/// with a gain averaged over the band filter, which differs from `g` where neighbours
/// differ, so the gains are corrected by the difference, `iterations` times.
pub fn octave_eq_for_band_gains(sample_rate: u32, band_db: &[f64; OCTAVE_BANDS], iterations: usize) -> [f64; OCTAVE_BANDS] {
    let mut g = *band_db;
    for _ in 0..iterations {
        let got = octave_eq_band_gains_db(sample_rate, &g);
        for b in 0..OCTAVE_BANDS {
            g[b] += band_db[b] - got[b];
        }
    }
    g
}

/// The octave gains in dB (`10 log10` of the energy ratio) that bring `reverb`'s band
/// energies to `ir`'s, each band's energy from its fit's onset on. Fit both responses
/// with [`fit_octave_decays`](super::fit_octave_decays) and `onset:
/// Some(t)` ([`DecayFitOptions`](super::DecayFitOptions)) at the correction time `t`
/// of each (usually the same delay after each response's start: the reverb fed the dry
/// signal when the measured response begins).
///
/// A band missing from either set (`None`, or no energy) takes the nearest band's gain,
/// lower bands first. With none at all, every gain is 0.
pub fn tone_correction_db(
    ir: &[Option<DecayFit>; OCTAVE_BANDS],
    reverb: &[Option<DecayFit>; OCTAVE_BANDS],
) -> [f64; OCTAVE_BANDS] {
    let mut gain = [None; OCTAVE_BANDS];
    for (b, g) in gain.iter_mut().enumerate() {
        if let (Some(h), Some(r)) = (&ir[b], &reverb[b]) {
            let (eh, er) = (h.measured_remaining(), r.measured_remaining());
            if eh > 0.0 && er > 0.0 {
                *g = Some(10.0 * (eh / er).scalar_log10());
            }
        }
    }
    let mut out = [0.0; OCTAVE_BANDS];
    for (b, o) in out.iter_mut().enumerate() {
        *o = (0..OCTAVE_BANDS)
            .flat_map(|d| [b.checked_sub(d), Some(b + d)])
            .flatten()
            .find_map(|k| gain.get(k).copied().flatten())
            .unwrap_or(0.0);
    }
    out
}
