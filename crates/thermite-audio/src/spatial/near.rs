//! Near-field cues for sources closer than about a metre: the level difference between
//! the ears grows sharply as a lateral source approaches the head, mostly at low
//! frequencies, while the time difference hardly changes (Brungart and Rabinowitz,
//! JASA 106(3), 1999). HRIR sets measured at one distance (SADIE II at 1.2 m, MIT KEMAR
//! at 1.4 m) carry none of it.
//!
//! - [`NearField`] + [`Shelf`]: per-ear distance variation functions (DVF) of a rigid
//!   sphere, `H(r) / H(r_ref)` (Duda and Martens, JASA 104(5), 1998, and the DVF method of
//!   Kan, Jin and van Schaik, JASA 125(4), 2009), each fitted at init by a first-order
//!   shelf (DC gain, high-frequency gain, corner) as Spagnol, Geronazzo and Avanzini
//!   (EUSIPCO 2012) and Spagnol, Tavazzi and Avanzini (Applied Acoustics 115, 2017)
//!   do. Their fitted coefficient tables are not used: the fits are regenerated here
//!   from the sphere series. For per-source HRIR paths:
//!   [`DirectBank::set_shelves`](super::direct::DirectBank::set_shelves).
//! - [`NearPath`]: Resonance Audio's near-field effect, a perceptual shortcut for voices
//!   on the ambisonic bus: a bass-boost shelf of the mono signal, cardioid-panned to a
//!   stereo bus added after the binaural decode, with a gain rising as `1 / r - 1`
//!   inside 1 m (Resonance Audio, Apache-2.0: `dsp/near_field_processor.cc`,
//!   `graph/near_field_effect_node.cc`).

use alloc::vec;
use alloc::vec::Vec;

use thermite::element::FloatElement;
use thermite::math::ScalarMath;
use thermite::prelude::*;

use thermite_dsp::math::flush;
use crate::policy::DefaultAudioPolicy;

/// A first-order filter `(b0 + b1 z^-1) / (1 - p z^-1)`, run as `y = b0 x + (b1 x[-1] +
/// p y[-1])`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Shelf<E> {
    /// Gain of the current input.
    pub b0: E,
    /// Gain of the previous input.
    pub b1: E,
    /// Pole: feedback gain of the previous output.
    pub p: E,
}

#[thermite::no_panic_all]
impl<E: FloatElement + ScalarMath> Shelf<E> {
    /// Passes samples through unchanged (`b0 = 1`, `b1 = p = 0`).
    pub const IDENTITY: Self = Self {
        b0: E::ONE,
        b1: E::ZERO,
        p: E::ZERO,
    };

    /// The shelf with gain `g0` at DC and `ginf` at Nyquist, corner `fc` Hz at sample
    /// rate `rate`: the bilinear transform of
    /// `$H(s) = \frac{g_\infty s + g_0 \omega_c}{s + \omega_c}$` prewarped at `$\omega_c$`.
    /// With `$w = \tan(\pi f_c / f_s)$`:
    ///
    /// ```math
    /// b_0 = \frac{g_\infty + g_0 w}{1 + w}, \qquad b_1 = \frac{g_0 w - g_\infty}{1 + w}, \qquad p = \frac{1 - w}{1 + w},
    /// ```
    ///
    /// so `$H(1) = \frac{b_0 + b_1}{1 - p} = g_0$` and `$H(-1) = \frac{b_0 - b_1}{1 + p} = g_\infty$`.
    pub fn from_gains(g0: E, ginf: E, fc: E, rate: E) -> Self {
        let w = (E::PI * fc / rate).scalar_tan();
        let d = E::ONE + w;
        Self {
            b0: (ginf + g0 * w) / d,
            b1: (g0 * w - ginf) / d,
            p: (E::ONE - w) / d,
        }
    }

    /// Magnitude response at `f` Hz for sample rate `rate`.
    pub fn magnitude(&self, f: E, rate: E) -> E {
        let (s, c) = (E::TAU * f / rate).scalar_sin_cos();
        // e^{-jw} = c - j s.
        let (nr, ni) = (self.b0 + self.b1 * c, -self.b1 * s);
        let (dr, di) = (E::ONE - self.p * c, self.p * s);
        ((nr * nr + ni * ni) / (dr * dr + di * di)).scalar_sqrt()
    }
}

/// The DC response of a rigid sphere to a point source at `rho` radii from its centre,
/// at the surface point `gamma` away from the source direction (`cos_gamma`), relative to
/// the free field at the centre: the low-frequency limit of [`sphere_response`],
/// `sum_m (2m + 1) / (m + 1) P_m(cos_gamma) rho^-m` (each term's small-argument
/// Hankel ratio, see there). Converges for `rho > 1`.
pub fn sphere_dc(rho: f64, cos_gamma: f64) -> f64 {
    assert!(rho > 1.0, "source must be outside the sphere");
    let x = 1.0 / rho;
    let (mut p0, mut p1) = (1.0, cos_gamma);
    let mut sum = 1.0;
    let mut xm = 1.0;
    let mut m = 1usize;
    loop {
        xm *= x;
        let term = (2 * m + 1) as f64 / (m + 1) as f64 * p1 * xm;
        sum += term;
        // |P_m| <= 1, so the tail is below 2 x^m / (1 - x).
        if 2.0 * xm < 1e-17 * (1.0 - x) || m > 100_000 {
            return sum;
        }
        let next = ((2 * m + 1) as f64 * cos_gamma * p1 - m as f64 * p0) / (m + 1) as f64;
        (p0, p1) = (p1, next);
        m += 1;
    }
}

/// Pressure on a rigid sphere of radius `a` from a point source at distance `rho a`
/// from its centre, at the surface point `gamma` away from the source direction, as a
/// complex ratio `(re, im)` to the free-field pressure at the centre with the sphere
/// absent (Duda and Martens, JASA 104(5), 1998):
///
/// `H = -(rho / mu) e^{-i mu rho} sum_m (2m + 1) P_m(cos gamma) h_m(mu rho) / h_m'(mu)`
///
/// with `mu = k a` (`k = 2 pi f / c`) and `h_m` the outgoing spherical Hankel function
/// (time factor `e^{-i w t}`). Derivation: expand the point source in spherical waves,
/// add the scattered wave that makes the radial velocity vanish at `r = a`, and use the
/// Wronskian `j_m y_m' - j_m' y_m = 1 / x^2`.
///
/// Evaluation: `h_m(x) = e^{ix} q_m(x)` with `q_0 = -i / x`, `q_1 = -(x + i) / x^2` and
/// `q_{m+1} = (2m + 1) / x q_m - q_{m-1}`. The terms are formed from the ratios `q_m /
/// q_{m-1}` (no overflow at small `mu`, where `q_m` grows like `(2m - 1)!! / x^{m+1}`),
/// and `h_m' = e^{ix} (q_{m-1} - (m + 1) q_m / x)`. The series is summed until its
/// terms, past `m > mu rho`, stay below `1e-15` of the sum.
pub fn sphere_response(rho: f64, mu: f64, cos_gamma: f64) -> (f64, f64) {
    assert!(rho > 1.0 && mu > 0.0, "source outside the sphere, positive frequency");
    type C = (f64, f64);
    let mul = |a: C, b: C| (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0);
    let div = |a: C, b: C| {
        let d = b.0 * b.0 + b.1 * b.1;
        ((a.0 * b.0 + a.1 * b.1) / d, (a.1 * b.0 - a.0 * b.1) / d)
    };
    let (x0, x1) = (mu, mu * rho);
    // s_m(x) = q_m / q_{m-1}, s_1 = q_1 / q_0 = (x + i) / (i x) = 1 / x - i.
    let mut s0: C = (1.0 / x0, -1.0);
    let mut s1: C = (1.0 / x1, -1.0);
    // A_m = q_m(x1) / q_m(x0), B_m = h_m'(x0) / (e^{i x0} q_m(x0)).
    let mut a: C = (1.0 / rho, 0.0);
    let b0: C = (-s0.0, -s0.1);
    let mut sum = div(a, b0);
    let (mut p0, mut p1) = (1.0, cos_gamma);
    let mut small = 0;
    let mut m = 1usize;
    while m < 5000 {
        if m > 1 {
            let k = (2 * m - 1) as f64;
            let inv0 = div((1.0, 0.0), s0);
            let inv1 = div((1.0, 0.0), s1);
            s0 = (k / x0 - inv0.0, -inv0.1);
            s1 = (k / x1 - inv1.0, -inv1.1);
        }
        a = mul(a, div(s1, s0));
        let inv = div((1.0, 0.0), s0);
        let b: C = (inv.0 - (m + 1) as f64 / x0, inv.1);
        let t = div(a, b);
        let w = (2 * m + 1) as f64 * p1;
        let term = (w * t.0, w * t.1);
        sum = (sum.0 + term.0, sum.1 + term.1);
        let mag = (term.0 * term.0 + term.1 * term.1).sqrt();
        let total = (sum.0 * sum.0 + sum.1 * sum.1).sqrt();
        if m as f64 > x1 && mag < 1e-15 * total {
            small += 1;
            if small == 3 {
                break;
            }
        } else {
            small = 0;
        }
        let next = ((2 * m + 1) as f64 * cos_gamma * p1 - m as f64 * p0) / (m + 1) as f64;
        (p0, p1) = (p1, next);
        m += 1;
    }
    // -(rho / mu) e^{-i mu} sum.
    let (s, c) = (-mu).scalar_sin_cos();
    let h = mul((c, s), sum);
    (-rho / mu * h.0, -rho / mu * h.1)
}

/// Lane element types [`NearField`] keeps a lookup copy for (`f32` and `f64`).
pub trait NearElement: FloatElement + ScalarMath {
    /// The table in this element type.
    #[doc(hidden)]
    fn columns(table: &NearField) -> &[[Self; 3]];
    /// `(ln r_min, rows per unit ln r, ln r_ref, rate)` in this element type.
    #[doc(hidden)]
    fn scales(table: &NearField) -> [Self; 4];
}

#[thermite::no_panic_all]
impl NearElement for f32 {
    #[inline(always)]
    fn columns(table: &NearField) -> &[[Self; 3]] {
        &table.table32
    }

    #[inline(always)]
    fn scales(table: &NearField) -> [Self; 4] {
        table.scales.map(|v| v as f32)
    }
}

#[thermite::no_panic_all]
impl NearElement for f64 {
    #[inline(always)]
    fn columns(table: &NearField) -> &[[Self; 3]] {
        &table.table
    }

    #[inline(always)]
    fn scales(table: &NearField) -> [Self; 4] {
        table.scales
    }
}

/// Near-field shelves from a rigid-sphere head model, fitted once for one sample rate.
///
/// For source distance `r` and incidence angle `gamma` at an ear (the angle between the
/// source direction and the ear's axis), the distance variation function is the sphere
/// response at `r` over the one at the HRIR set's measurement distance `r_ref`,
/// `D = H(r / a) / H(r_ref / a)` ([`sphere_response`]): it carries what changes with
/// distance (head shadow, proximity), not the `1 / r` law, which the distance gain
/// already applies. Ears sit at `+-y` (left, right), the classic spherical-head model,
/// so `cos gamma = +-dir_y`.
///
/// Each table entry (rows: [`ROWS`](Self::ROWS) distances log-spaced from `r_min` to
/// `r_ref`, columns: incidence `0..=180` degrees in [`ANGLE_STEP`](Self::ANGLE_STEP)
/// steps) is a [`Shelf`]: `g0` = the exact DC ratio ([`sphere_dc`]), `ginf` and `fc`
/// fitted by least squares in dB to `|D|` at [`FIT_POINTS`](Self::FIT_POINTS)
/// log-spaced frequencies from 100 Hz to 16 kHz (or 0.45 of the rate). Lookups
/// interpolate `ln g0`, `ln ginf` and `ln fc` bilinearly in `ln r` and angle. At `r >=
/// r_ref` the shelf is exactly the identity, so the model is continuous at `r_ref` and
/// adds nothing to far sources. Below `r_min` it holds `r_min`'s entry.
///
/// Building evaluates `ROWS x 19 x FIT_POINTS` sphere series (init time, tens of
/// milliseconds).
#[derive(Debug, Clone)]
pub struct NearField {
    /// `[row][angle]` of `(ln g0, ln ginf, ln fc)`.
    table: Vec<[f64; 3]>,
    table32: Vec<[f32; 3]>,
    /// `(ln r_min, rows per unit ln r, ln r_ref, rate)`.
    scales: [f64; 4],
    head_radius: f64,
    r_ref: f64,
}

/// `(ln g0, ln ginf, ln fc)` of the shelf fitted to `target` (dB of `|D|` at the
/// frequencies `freqs`), `g0` fixed by `g0_db`: alternating golden-section searches
/// over `ginf` (dB) and `ln fc`, from `ginf` = the mean of the top four targets and `fc`
/// = 1 kHz.
#[thermite::no_panic]
fn fit_shelf(g0_db: f64, freqs: &[f64], target: &[f64], rate: f64) -> [f64; 3] {
    let g0 = 10f64.powf(g0_db / 20.0);
    let cost = |ginf_db: f64, ln_fc: f64| -> f64 {
        let s = Shelf::from_gains(g0, 10f64.powf(ginf_db / 20.0), ln_fc.exp(), rate);
        freqs
            .iter()
            .zip(target)
            .map(|(&f, &t)| (20.0 * s.magnitude(f, rate).log10() - t).powi(2))
            .sum()
    };
    let golden = |lo: f64, hi: f64, c: &dyn Fn(f64) -> f64| -> f64 {
        let r = (5f64.sqrt() - 1.0) / 2.0;
        let (mut a, mut b) = (lo, hi);
        let (mut x1, mut x2) = (b - r * (b - a), a + r * (b - a));
        let (mut f1, mut f2) = (c(x1), c(x2));
        for _ in 0..40 {
            if f1 < f2 {
                b = x2;
                (x2, f2) = (x1, f1);
                x1 = b - r * (b - a);
                f1 = c(x1);
            } else {
                a = x1;
                (x1, f1) = (x2, f2);
                x2 = a + r * (b - a);
                f2 = c(x2);
            }
        }
        (a + b) / 2.0
    };
    let n = target.len();
    let mut ginf = target[n - 4..].iter().sum::<f64>() / 4.0;
    let mut ln_fc = 1000f64.ln();
    let (lo_f, hi_f) = (50f64.ln(), (0.49 * rate).ln());
    for _ in 0..4 {
        ln_fc = golden(lo_f, hi_f, &|v| cost(ginf, v));
        ginf = golden(ginf - 12.0, ginf + 12.0, &|v| cost(v, ln_fc));
    }
    let to_ln = core::f64::consts::LN_10 / 20.0;
    [g0_db * to_ln, ginf * to_ln, ln_fc]
}

#[thermite::no_panic_all]
impl NearField {
    /// Distance rows of the table.
    pub const ROWS: usize = 24;
    /// Incidence-angle step of the table (degrees).
    pub const ANGLE_STEP: usize = 10;
    /// Frequencies per fit.
    pub const FIT_POINTS: usize = 40;
    const ANGLES: usize = 180 / Self::ANGLE_STEP + 1;

    /// The model for sample rate `rate`, head radius `head_radius` (m), the HRIR set's
    /// measurement distance `r_ref` (m), closest modelled distance `r_min` (m) and speed
    /// of sound `speed` (m/s).
    ///
    /// Head radius: 8.75 cm is the spherical-head value Spagnol et al. use (EUSIPCO
    /// 2012).
    ///
    /// # Panics
    ///
    /// If `r_min <= head_radius` or `r_ref <= r_min`.
    #[may_panic]
    pub fn new(rate: f64, head_radius: f64, r_ref: f64, r_min: f64, speed: f64) -> Self {
        assert!(r_min > head_radius && r_ref > r_min, "need head_radius < r_min < r_ref");
        let (rows, angles) = (Self::ROWS, Self::ANGLES);
        let top = (16000f64).min(0.45 * rate);
        let freqs: Vec<f64> = (0..Self::FIT_POINTS)
            .map(|i| 100.0 * (top / 100.0).powf(i as f64 / (Self::FIT_POINTS - 1) as f64))
            .collect();
        let (ln_min, ln_ref) = (r_min.ln(), r_ref.ln());
        let rho_ref = r_ref / head_radius;
        let mut table = vec![[0.0; 3]; rows * angles];
        let mut target = vec![0.0; freqs.len()];
        let mut reference = vec![0.0; freqs.len()];
        let db = |h: (f64, f64)| 10.0 * (h.0 * h.0 + h.1 * h.1).log10();
        for col in 0..angles {
            let cos = ((col * Self::ANGLE_STEP) as f64).to_radians().cos();
            for (k, &f) in freqs.iter().enumerate() {
                let mu = core::f64::consts::TAU * f * head_radius / speed;
                reference[k] = db(sphere_response(rho_ref, mu, cos));
            }
            for row in 0..rows - 1 {
                let r = (ln_min + (ln_ref - ln_min) * row as f64 / (rows - 1) as f64).exp();
                let rho = r / head_radius;
                for (k, &f) in freqs.iter().enumerate() {
                    let mu = core::f64::consts::TAU * f * head_radius / speed;
                    target[k] = db(sphere_response(rho, mu, cos)) - reference[k];
                }
                let g0_db = 20.0 * (sphere_dc(rho, cos) / sphere_dc(rho_ref, cos)).log10();
                table[row * angles + col] = fit_shelf(g0_db, &freqs, &target, rate);
            }
            // At r_ref the ratio is 1: unit gains, and the corner continues the row below.
            let below = table[(rows - 2) * angles + col][2];
            table[(rows - 1) * angles + col] = [0.0, 0.0, below];
        }
        let table32 = table.iter().map(|e| e.map(|v| v as f32)).collect();
        let scales = [ln_min, (rows - 1) as f64 / (ln_ref - ln_min), ln_ref, rate];
        Self {
            table,
            table32,
            scales,
            head_radius,
            r_ref,
        }
    }

    /// Head radius (m).
    pub fn head_radius(&self) -> f64 {
        self.head_radius
    }

    /// The HRIR set's measurement distance (m), where the shelves become the identity.
    pub fn r_ref(&self) -> f64 {
        self.r_ref
    }

    /// Interpolated `(g0, ginf, fc)` for distance `r` (m) at incidence `cos_gamma`.
    pub fn gains<E: NearElement>(&self, r: E, cos_gamma: E) -> (E, E, E) {
        let t = E::columns(self);
        let [ln_min, scale, _, _] = E::scales(self);
        let (rows, angles) = (Self::ROWS, Self::ANGLES);
        let u = if r > E::ZERO {
            (r.scalar_ln() - ln_min) * scale
        } else {
            E::ZERO
        };
        let u = if u > E::ZERO { u } else { E::ZERO };
        let c = if cos_gamma > E::ONE {
            E::ONE
        } else if cos_gamma < -E::ONE {
            -E::ONE
        } else {
            cos_gamma
        };
        let v = c.scalar_acos() * E::from_int((180 / Self::ANGLE_STEP) as thermite::LargeInt) / E::PI;
        // Integer cells by comparison (the values are small and non-negative).
        let mut i = 0usize;
        while i + 2 < rows && E::from_int((i + 1) as thermite::LargeInt) <= u {
            i += 1;
        }
        let mut j = 0usize;
        while j + 2 < angles && E::from_int((j + 1) as thermite::LargeInt) <= v {
            j += 1;
        }
        let fu = u - E::from_int(i as thermite::LargeInt);
        let fu = if fu > E::ONE { E::ONE } else { fu };
        let fv = v - E::from_int(j as thermite::LargeInt);
        let fv = if fv > E::ONE { E::ONE } else { fv };
        // `new` builds `rows * angles` cells, and `i + 1 < rows`, `j + 1 < angles`.
        let at = |a: usize, b: usize| t.get(a * angles + b).copied().unwrap_or([E::ZERO; 3]);
        let mut out = [E::ZERO; 3];
        for (c, o) in out.iter_mut().enumerate() {
            let lo = at(i, j)[c] + fv * (at(i, j + 1)[c] - at(i, j)[c]);
            let hi = at(i + 1, j)[c] + fv * (at(i + 1, j + 1)[c] - at(i + 1, j)[c]);
            *o = (lo + fu * (hi - lo)).scalar_exp();
        }
        (out[0], out[1], out[2])
    }

    /// The shelf for one ear: distance `r` (m), incidence `cos_gamma`. Exactly
    /// [`Shelf::IDENTITY`] at `r >= r_ref`.
    pub fn shelf<E: NearElement>(&self, r: E, cos_gamma: E) -> Shelf<E> {
        let [_, _, ln_ref, rate] = E::scales(self);
        if r > E::ZERO && r.scalar_ln() >= ln_ref {
            return Shelf::IDENTITY;
        }
        let (g0, ginf, fc) = self.gains(r, cos_gamma);
        Shelf::from_gains(g0, ginf, fc, rate)
    }

    /// Left and right shelves for a source at distance `r` (m) in head-frame unit
    /// direction `dir` (x front, y left, z up).
    pub fn shelves<E: NearElement>(&self, r: E, dir: [E; 3]) -> [Shelf<E>; 2] {
        [self.shelf(r, dir[1]), self.shelf(r, -dir[1])]
    }
}

/// Resonance Audio's near-field gain: `1 / max(r, 0.1) - 1` inside 1 m, else 0 (0..9),
/// times `user / 9` (`kMinNearFieldDistance = 0.1`, `kNearFieldThreshold = 1`,
/// `kMaxNearFieldEffectGain = 9` in its `constants_and_types.h`;
/// `ComputeNearFieldEffectGain` in `distance_attenuation.cc`, Apache-2.0).
#[inline(always)]
#[thermite::no_panic]
pub fn resonance_gain<V: FloatVector>(r: V, user: V::Element) -> V {
    let tenth: V = thermite::const_splat!(ratio <V::Element>: 1 / 10);
    let g = V::ONE / r.max(tenth) - V::ONE;
    let nine = const { <V::Element as FloatElement>::ConstInt::<9>::VALUE };
    r.cmp_lt(V::ONE).select(g, V::ZERO) * V::splat(user / nine)
}

/// Resonance Audio's cardioid stereo pan `0.5 (1 + cos(+-90 deg - az) cos(el))`
/// (`CalculateStereoPanGains`, `stereo_panner.cc`), which for unit direction `dir_y`
/// (left) is `[(1 + y) / 2, (1 - y) / 2]`.
#[inline(always)]
#[thermite::no_panic]
pub fn resonance_pan<V: FloatVector>(dir_y: V) -> [V; 2] {
    [(V::ONE + dir_y) * V::HALF, (V::ONE - dir_y) * V::HALF]
}

/// The delay (samples) Resonance Audio puts on the near path so it lines up with its
/// HRTF path: `floor(0.00066667 rate) - 1` (`kMeanHrtfGroupDelaySeconds` minus
/// `kMeanShelfFilterGroupDelaySamples`, `near_field_processor.cc`). Our HRTF paths have
/// their own group delays (the direct path's onsets, the bus decoder's filters), so this
/// is only a starting value.
#[thermite::no_panic]
pub fn resonance_delay(rate: f64) -> usize {
    ((0.000_666_67 * rate) as usize).saturating_sub(1)
}

/// Resonance Audio's near-field effect, one voice per lane (`near_field_processor.cc`,
/// `near_field_effect_node.cc`, Apache-2.0): each voice's signal through a bass-boost
/// shelf `HP2(x) - 2 LP2(x)`, with `LP2` and `HP2` its crossover pair at 1 kHz (each a
/// squared first-order bilinear section, `k = tan(pi fc / fs)`: the biquads of
/// `ComputeDualBandBiquadCoefficients`, whose denominator is `(1 + k)^2`), times per-lane
/// stereo gains (from [`resonance_gain`] and [`resonance_pan`]), summed over lanes into
/// stereo frames. Add the result to the binaural output, delayed by
/// [`resonance_delay`] or to match the HRTF path.
///
/// With `lp` the first-order section and `hp = 1 - lp` its complement, `HP2 - LP2 =
/// (hp - lp)(hp + lp) = 1 - 2 lp`, so the shelf is `x - 2 a - lp(a)` with `a = lp(x)`:
/// two one-poles. Gain `-2` (+6 dB, inverted) at DC and 1 at Nyquist.
///
/// Gains ramp linearly across each call to the targets of
/// [`set_gains`](Self::set_gains).
#[derive(Debug, Clone, Copy)]
pub struct NearPath<V> {
    /// One-pole `b (x + x[-1]) + p y[-1]`.
    b: V,
    p: V,
    /// Per stage: last input and output.
    state: [[V; 2]; 2],
    gain: [V; 2],
    gain_to: [V; 2],
}

#[thermite::no_panic_all]
impl<V: FloatVector> NearPath<V>
where
    V::Element: ScalarMath,
{
    /// Crossover frequency (Hz), `kCrossOverFrequencyHz`.
    pub const CROSSOVER: f64 = 1000.0;

    /// A silent path (zero gains) at sample rate `rate`.
    #[inline(always)]
    pub fn new(rate: V::Element) -> Self {
        let fc = const { <V::Element as FloatElement>::ConstInt::<1000>::VALUE };
        let k = (V::Element::PI * fc / rate).scalar_tan();
        let d = V::Element::ONE + k;
        Self {
            b: V::splat(k / d),
            p: V::splat((V::Element::ONE - k) / d),
            state: [[V::ZERO; 2]; 2],
            gain: [V::ZERO; 2],
            gain_to: [V::ZERO; 2],
        }
    }

    /// Left and right gains per lane, reached by the end of the next
    /// [`process`](Self::process).
    #[inline(always)]
    pub fn set_gains(&mut self, gains: [V; 2]) {
        self.gain_to = gains;
    }

    /// Clears the filter state of the lanes in `mask` (for a new voice).
    #[inline(always)]
    pub fn clear_lanes(&mut self, mask: V::Mask) {
        for s in self.state.iter_mut() {
            for v in s.iter_mut() {
                *v = mask.select(V::ZERO, *v);
            }
        }
    }

    /// Adds the near path of `input` (`[T][LANES]`) to `output` (stereo frames `[T][2]`).
    ///
    /// # Panics
    ///
    /// If the frame counts differ.
    #[inline(always)]
    #[may_panic]
    pub fn process(&mut self, input: &[V::Element], output: &mut [V::Element]) {
        near_path_process::<V>(self, input, output);
    }
}

/// One one-pole section `y = b (x + x[-1]) + p y[-1]`, where `s` is `[x[-1], y[-1]]`.
#[inline(always)]
#[thermite::no_panic]
fn one_pole<V: FloatVector>(b: V, p: V, s: &mut [V; 2], x: V) -> V {
    let y = b.mul_adde(x + s[0], p * s[1]);
    *s = [x, flush::<V, DefaultAudioPolicy>(y)];
    y
}

#[thermite::dispatch(V)]
fn near_path_process<V: FloatVector>(path: &mut NearPath<V>, input: &[V::Element], output: &mut [V::Element])
where
    V::Element: ScalarMath,
{
    let l = V::LANES;
    let frames = input.len() / l;
    assert!(
        input.len() == frames * l && output.len() == 2 * frames,
        "frame counts differ"
    );
    if frames == 0 {
        return;
    }
    let dt = V::ONE / V::splat(<V::Element as FloatElement>::from_int(frames as thermite::LargeInt));
    let step = [
        (path.gain_to[0] - path.gain[0]) * dt,
        (path.gain_to[1] - path.gain[1]) * dt,
    ];
    let (b, p) = (path.b, path.p);
    let mut g = path.gain;
    let [mut s0, mut s1] = path.state;
    for (x, out) in input.chunks_exact(l).zip(output.as_chunks_mut::<2>().0) {
        let x = V::from_slice(x);
        let a = one_pole(b, p, &mut s0, x);
        let lp2 = one_pole(b, p, &mut s1, a);
        let y = x - (a + a) - lp2;
        g[0] += step[0];
        g[1] += step[1];
        out[0] = out[0] + (y * g[0]).sum_elements();
        out[1] = out[1] + (y * g[1]).sum_elements();
    }
    path.state = [s0, s1];
    path.gain = path.gain_to;
}
