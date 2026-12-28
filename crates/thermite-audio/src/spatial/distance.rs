//! Distance and propagation for many voices: gain laws, reverb send, air absorption
//! (ISO 9613-1), source spread, directivity and band gains, propagation delay.
//!
//! Everything a source's distance changes splits into two rates. Per block, lanes =
//! voices: the distance gain ([`DistanceLaw`]), the reverb send ([`ReverbSend`]), the
//! air-absorption coefficients ([`AirTable::coefs_p`]), per-degree spread gains ([`cap_gains`],
//! folded into the encoder's weights by
//! [`Encoder::encode_scaled`](super::ambisonics::Encoder::encode_scaled)) and the
//! propagation delay ([`delay_samples`], for a [`Tap`](thermite_dsp::delay::Tap) or the
//! [`Propagation`](super::propagation::Propagation) node). Per sample: the
//! [`AirFilter`] and [`TriBand`] nodes, whose parameters ramp across each block.
//!
//! Sources: ISO 9613-1:1993 and Bass, Sutherland, Zuckerwar, Blackstock, Hester, JASA
//! 97(1), 1995 (air absorption); Barron and Lee, JASA 84(2), 1988 (reverb level). Each
//! item cites its own.

use alloc::vec::Vec;

use num_traits::NumCast;
use thermite::element::FloatElement;
use thermite::math::policy::Policy;
use thermite::math::{ScalarMath, TranscendentalMath, TranscendentalMathWithPolicy};
use thermite::prelude::*;
use thermite_complex::{Complex, RealValue};
use thermite_dual::Dual;

use thermite_dsp::filter::{Bin, FirstOrderCoefs, FrequencyResponse};
use thermite_dsp::math::flush;
use thermite_dsp::node::Node;

/// How a source's amplitude falls with distance `r` (metres). Every law is 1 at its
/// reference / minimum distance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DistanceLaw<E> {
    /// `(reference^2 / (r^2 + soft^2))^(rolloff / 2)`: the free-field `1 / r` at
    /// `rolloff = 1`, softened inside `soft` (about a head radius) so there is no
    /// singularity and no clamp corner. No engine ships exactly this.
    SoftInverse {
        /// Distance of unit gain, metres.
        reference: E,
        /// Softening radius, metres.
        soft: E,
        /// Exponent of the `1 / r` falloff.
        rolloff: E,
    },
    /// `min / max(r, min)` (Steam Audio's default, `min = 1`).
    InverseClamped {
        /// Distance of unit gain, and the clamp below it, metres.
        min: E,
    },
    /// `min / (min + rolloff (r' - min))`, `r'` = `r` clamped to `[min, max]` (OpenAL
    /// `AL_INVERSE_DISTANCE_CLAMPED`, and Web Audio `"inverse"` when `max` is infinite,
    /// as Web Audio does not clamp at the far end).
    InverseRolloff {
        /// Distance of unit gain, and the clamp below it, metres.
        min: E,
        /// Distance past which the gain holds, metres.
        max: E,
        /// Rolloff factor.
        rolloff: E,
    },
    /// `max(0, 1 - rolloff (r' - min) / (max - min))` (OpenAL
    /// `AL_LINEAR_DISTANCE_CLAMPED` with a floor at 0, and the plain linear falloff of
    /// Unreal / Unity at `rolloff = 1`).
    Linear {
        /// Distance of unit gain, and the clamp below it, metres.
        min: E,
        /// Distance past which the gain holds, metres.
        max: E,
        /// Rolloff factor.
        rolloff: E,
    },
    /// `(r' / min)^-rolloff` (OpenAL `AL_EXPONENT_DISTANCE_CLAMPED`, and Web Audio
    /// `"exponential"` when `max` is infinite).
    Exponential {
        /// Distance of unit gain, and the clamp below it, metres.
        min: E,
        /// Distance past which the gain holds, metres.
        max: E,
        /// Exponent of the falloff.
        rolloff: E,
    },
}

#[thermite::no_panic_all]
impl<E: FloatElement> DistanceLaw<E> {
    /// The gain at distance `r`, one distance per lane, math under policy `P`.
    #[inline(always)]
    pub fn gain_p<V, P>(&self, r: V) -> V
    where
        V: TranscendentalMathWithPolicy<Element = E>,
        P: Policy,
    {
        match *self {
            Self::SoftInverse {
                reference,
                soft,
                rolloff,
            } => {
                let q = (r * r + V::splat(soft * soft)) / V::splat(reference * reference);
                (q.ln_p::<P>() * V::splat(rolloff * E::FRAC_1_2)).neg().exp_p::<P>()
            }
            Self::InverseClamped { min } => V::splat(min) / r.max(V::splat(min)),
            Self::InverseRolloff { min, max, rolloff } => {
                let rc = r.max(V::splat(min)).min(V::splat(max));
                V::splat(min) / V::splat(rolloff).mul_adde(rc - V::splat(min), V::splat(min))
            }
            Self::Linear { min, max, rolloff } => {
                let rc = r.max(V::splat(min)).min(V::splat(max));
                // An empty range holds the gain at 1.
                let slope = V::splat(if max > min { rolloff / (max - min) } else { E::ZERO });
                slope.nmul_adde(rc - V::splat(min), V::ONE).max(V::ZERO)
            }
            Self::Exponential { min, max, rolloff } => {
                let rc = r.max(V::splat(min)).min(V::splat(max));
                ((rc / V::splat(min)).ln_p::<P>() * V::splat(rolloff))
                    .neg()
                    .exp_p::<P>()
            }
        }
    }
}

/// Reverb send gain against distance. In a diffuse field the reverberant level hardly
/// depends on distance while the direct sound falls as `1 / r`, so the send is NOT the
/// direct gain: their ratio is the direct-to-reverberant ratio, the strongest absolute
/// distance cue in rooms (Bronkhorst and Houtgast, Nature 397, 1999).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ReverbSend<E> {
    /// Constant send (classic diffuse-field theory).
    Constant(E),
    /// Barron and Lee's revised theory (JASA 84(2), 1988): late energy decays with the
    /// propagation time `r / c` at the room's decay rate, so the amplitude send is
    /// `$g \exp\left(-\frac{3 \ln 10 \, r}{c \, T_{60}}\right)$` (energy
    /// `$\exp(-6 \ln 10 \, t / T_{60})$` at `t = r / c`, their `$e^{-0.04 r / T}$` at
    /// `c = 343`).
    Barron {
        /// Send at `r = 0`.
        gain: E,
        /// The room's 60 dB decay time, seconds.
        t60: E,
        /// Speed of sound, m/s.
        speed: E,
    },
    /// `gain (reference / r)^exponent`: a send falling more slowly than the direct
    /// sound for `exponent < 1`, constant for `r` below `reference / 100`.
    Power {
        /// Send at `reference`.
        gain: E,
        /// Distance of gain `gain`, metres.
        reference: E,
        /// Exponent of the falloff.
        exponent: E,
    },
}

#[thermite::no_panic_all]
impl<E: FloatElement> ReverbSend<E> {
    /// The send gain at distance `r`, one distance per lane.
    #[inline(always)]
    pub fn gain_p<V, P>(&self, r: V) -> V
    where
        V: TranscendentalMathWithPolicy<Element = E>,
        P: Policy,
    {
        match *self {
            Self::Constant(g) => V::splat(g),
            Self::Barron { gain, t60, speed } => {
                let rate = const { E::ConstInt::<3>::VALUE } * E::LN_10 / (speed * t60);
                (r * V::splat(rate)).neg().exp_p::<P>() * V::splat(gain)
            }
            Self::Power {
                gain,
                reference,
                exponent,
            } => {
                let near = V::splat(reference * const { E::ConstRatio::<1, 100>::VALUE });
                ((V::splat(reference) / r.max(near)).ln_p::<P>() * V::splat(exponent)).exp_p::<P>() * V::splat(gain)
            }
        }
    }
}

/// The critical distance (metres), where direct and reverberant energy are equal, by
/// Sabine: `$r_c = \sqrt{\frac{Q A}{16 \pi}}$` with absorption area
/// `$A = \frac{24 \ln 10 \, V}{c \, T_{60}}$` (Sabine's `$0.161 V / T_{60}$` at
/// `c = 343`), for room volume `volume` (m^3), decay time
/// `t60` (s), source directivity factor `q` (1 = omni) and speed of sound `speed`.
#[thermite::no_panic]
pub fn critical_distance(volume: f64, t60: f64, q: f64, speed: f64) -> f64 {
    let area = 24.0 * core::f64::consts::LN_10 * volume / (speed * t60);
    (q * area / (16.0 * core::f64::consts::PI)).scalar_sqrt()
}

/// Speed of sound (m/s) in air at `temp_c` degrees Celsius, relative humidity `rh` (%)
/// and pressure `kpa` (kPa), as an ideal gas: `$\sqrt{\gamma R T_v / M}$` with the U.S.
/// Standard Atmosphere 1976 dry-air constants (`gamma = 1.4`, `R = 8.31432 J / (mol K)`,
/// `M = 0.0289644 kg / mol`. At `rh = 0` this gives its tabulated 340.294 m/s at 15 C).
/// Humidity enters through the virtual temperature and the vapour pressure (Magnus
/// form, Bolton 1980), with `t` in Celsius and `p` the pressure:
///
/// ```math
/// T_v = \frac{T}{1 - (e / p)(1 - 0.622)}, \qquad e = \frac{\mathrm{rh}}{100} \cdot 0.6112 \exp\left(\frac{17.67\,t}{t + 243.5}\right) \text{ kPa}.
/// ```
///
/// It ignores the small drop in heat-capacity ratio with humidity, so humid air reads a
/// few tenths of a m/s high.
#[thermite::no_panic]
pub fn speed_of_sound(temp_c: f64, rh: f64, kpa: f64) -> f64 {
    let t = temp_c + 273.15;
    let e = rh / 100.0 * 0.6112 * (17.67 * temp_c / (temp_c + 243.5)).scalar_exp();
    let tv = t / (1.0 - e / kpa * (1.0 - 0.622));
    (1.4 * 8.31432 * tv / 0.0289644).scalar_sqrt()
}

/// Propagation delay in samples for distance `r` at sample rate `rate` and speed of
/// sound `speed`. Feeding it (ramped per sample) to a `delay::Tap` gives
/// time-of-flight and Doppler together.
#[inline(always)]
#[thermite::no_panic]
pub fn delay_samples<V: FloatVector>(r: V, rate: V::Element, speed: V::Element) -> V {
    r * V::splat(rate / speed)
}

/// Pure-tone atmospheric absorption in dB per metre at frequency `f` (Hz), temperature
/// `temp_c` (C), relative humidity `rh` (%) and pressure `kpa` (kPa), by ISO 9613-1
/// (Bass, Sutherland, Zuckerwar, Blackstock, Hester, JASA 97(1), 1995). Loss over a
/// distance `d` is `alpha d` dB. With `$p_a$` the pressure in atmospheres, `$\tau = T / 293.15$`
/// and `$f_{rO}$`, `$f_{rN}$` the oxygen and nitrogen relaxation frequencies from the
/// molar concentration of water vapour:
///
/// ```math
/// \alpha = 8.686 f^2 \left[ \frac{1.84 \times 10^{-11}}{p_a} \tau^{1/2} + \tau^{-5/2} \left( \frac{0.01275\, e^{-2239.1 / T}}{f_{rO} + f^2 / f_{rO}} + \frac{0.1068\, e^{-3352 / T}}{f_{rN} + f^2 / f_{rN}} \right) \right].
/// ```
#[thermite::no_panic]
pub fn iso9613_alpha(f: f64, temp_c: f64, rh: f64, kpa: f64) -> f64 {
    let t = temp_c + 273.15;
    let (t0, t01, pr) = (293.15, 273.16, 101.325);
    let pa = kpa / pr;
    let c = -6.8346 * (t01 / t).scalar_powf(1.261) + 4.6151;
    let h = rh * 10f64.scalar_powf(c) / pa;
    let tr = t / t0;
    let fro = pa * (24.0 + 4.04e4 * h * (0.02 + h) / (0.391 + h));
    let frn =
        pa * tr.scalar_powf(-0.5) * (9.0 + 280.0 * h * (-4.170 * (tr.scalar_powf(-1.0 / 3.0) - 1.0)).scalar_exp());
    let f2 = f * f;
    8.686
        * f2
        * (1.84e-11 / pa * tr.scalar_sqrt()
            + tr.scalar_powf(-2.5)
                * (0.01275 * (-2239.1 / t).scalar_exp() / (fro + f2 / fro)
                    + 0.1068 * (-3352.0 / t).scalar_exp() / (frn + f2 / frn)))
}

/// Coefficients of one first-order section `(b0 + b1 z^-1) / (1 - p z^-1)` of the air
/// filter, with `b1 = 1 - p - b0` (unity gain at DC). Storage `S` is one value per lane
/// (a vector) or one for every lane (a scalar, as the `f64` lookups return).
#[derive(Debug, Clone, Copy, PartialEq, thermite::Promote)]
pub struct AirCoefs<S> {
    /// Pole.
    pub p: S,
    /// Gain of the current input.
    pub b0: S,
}

/// The coefficients in `V`, field by field: per lane where the storage is.
#[thermite::no_panic_all]
impl<V, S: IntoVector<V>> IntoVector<AirCoefs<V>> for AirCoefs<S> {
    const IS_VECTOR: bool = S::IS_VECTOR;

    #[inline(always)]
    fn into_vector(self) -> AirCoefs<V> {
        AirCoefs {
            p: self.p.into_vector(),
            b0: self.b0.into_vector(),
        }
    }
}

#[thermite::no_panic_all]
impl<F: FloatElement> AirCoefs<F> {
    /// The pass-through section (`p = 0`, `b0 = 1`, `b1 = 0`). See
    /// [`bypass_v`](Self::bypass_v) for vector storage.
    #[inline(always)]
    pub fn bypass() -> Self {
        Self { p: F::ZERO, b0: F::ONE }
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> AirCoefs<V> {
    /// As [`bypass`](AirCoefs::bypass), in vector storage.
    #[inline(always)]
    pub fn bypass_v() -> Self {
        Self { p: V::ZERO, b0: V::ONE }
    }

    /// `b1 = 1 - p - b0`.
    #[inline(always)]
    pub fn b1(&self) -> V {
        V::ONE - self.p - self.b0
    }
}

#[thermite::no_panic_all]
impl AirCoefs<f64> {
    /// The section with pole `p` and zero `q`, scaled for unity DC: `b0 = (1 - p) / (1 -
    /// q)`, `b1 = -q b0`.
    pub fn from_pole_zero(p: f64, q: f64) -> Self {
        Self {
            p,
            b0: (1.0 - p) / (1.0 - q),
        }
    }

    /// The zero `q = -b1 / b0`.
    pub fn zero(&self) -> f64 {
        -(1.0 - self.p - self.b0) / self.b0
    }

    /// `(1 - t) a + t b`, coefficient-wise.
    pub fn lerp(a: Self, b: Self, t: f64) -> Self {
        Self {
            p: (1.0 - t) * a.p + t * b.p,
            b0: (1.0 - t) * a.b0 + t * b.b0,
        }
    }
}

/// One section, `$H = \frac{b_0 + b_1 z^{-1}}{1 - p z^{-1}}$`. The response of an
/// [`AirFilter`] of `N` sections is that of `[c; N]`.
#[thermite::no_panic_all]
impl<V: TranscendentalMath + RealValue, S: IntoVector<V>> FrequencyResponse<V> for AirCoefs<S> {
    #[inline(always)]
    fn response_at(&self, bin: &Bin<V>) -> Complex<V> {
        let c: AirCoefs<V> = self.into_vector();
        FirstOrderCoefs::new(c.b0, c.b1(), c.p).response_at(bin)
    }
}

/// The fit's loss cap (dB), as [`AirTable::LOSS_CAP`].
const LOSS_CAP: f64 = 60.0;

/// `10 / ln(10)`: dB of power per neper of `ln |H|^2`.
const DB_PER_LN: f64 = 10.0 / core::f64::consts::LN_10;

/// Loss in dB (uncapped) of `n` identical sections `c` at `cos w`.
#[thermite::no_panic]
fn section_loss_cos(n: usize, c: AirCoefs<f64>, cosw: f64) -> f64 {
    let b1 = 1.0 - c.p - c.b0;
    let num = c.b0 * c.b0 + b1 * b1 + 2.0 * c.b0 * b1 * cosw;
    let den = 1.0 + c.p * c.p - 2.0 * c.p * cosw;
    -(n as f64) * DB_PER_LN * (num / den).scalar_ln()
}

/// Loss in dB (uncapped) of `n` cascaded identical sections `c` at angular frequency
/// `w` (radians per sample): `-10 n log10 |H1(e^jw)|^2`.
#[thermite::no_panic]
pub fn air_loss(n: usize, c: AirCoefs<f64>, w: f64) -> f64 {
    section_loss_cos(n, c, w.scalar_cos())
}

type D2 = Dual<f64, 2>;

#[thermite::no_panic]
fn dual_ln(x: D2) -> D2 {
    x.chain(x.re.scalar_ln(), 1.0 / x.re)
}

/// `n` sections with pole `p` and zero `q`, at `c = cos w`, in dB:
/// `n [10 log10(1 + p^2 - 2pc) - 10 log10(1 + q^2 - 2qc) + 20 log10((1 - q) / (1 - p))]`.
#[thermite::no_panic]
fn pole_zero_loss(n: f64, p: D2, q: D2, c: f64) -> D2 {
    let lp = dual_ln(D2::ONE + p * p - p * (2.0 * c));
    let lq = dual_ln(D2::ONE + q * q - q * (2.0 * c));
    let lg = dual_ln(D2::ONE - q) - dual_ln(D2::ONE - p);
    (lp - lq + lg * 2.0) * (n * DB_PER_LN)
}

/// The fit's cost `sum r^2`, gradient `J^T r` and Gauss-Newton matrix `J^T J` at
/// `x = (p, q)`, with the exact Jacobian of the residuals from forward-mode duals.
#[thermite::no_panic]
fn fit_eval(n: f64, x: [f64; 2], cosw: &[f64], target: &[f64]) -> (f64, [f64; 2], [[f64; 2]; 2]) {
    let cap = LOSS_CAP;
    let p = D2::variable(x[0], 0);
    let q = D2::variable(x[1], 1);
    let mut cost = 0.0;
    let mut g = [0.0; 2];
    let mut a = [[0.0; 2]; 2];
    for (&c, &tg) in cosw.iter().zip(target) {
        let t = tg.min(cap);
        let w = 1.0 / (1.0 + t / 15.0);
        let l = pole_zero_loss(n, p, q, c);
        // Above the cap the model term is constant: zero partials.
        let (r, j) = if l.re > cap {
            (w * (cap - t), [0.0; 2])
        } else {
            (w * (l.re - t), [w * l.dual[0], w * l.dual[1]])
        };
        cost += r * r;
        for i in 0..2 {
            g[i] += j[i] * r;
            for k in 0..2 {
                a[i][k] += j[i] * j[k];
            }
        }
    }
    (cost, g, a)
}

/// Fits `n` identical pole-zero sections to the losses `target` (dB) at the
/// frequencies `cosw` (`cos w` per point), starting from `start = (p, q)`, and returns the
/// fitted `(p, q)`.
///
/// Weighted least squares in dB, residual `w (min(L, 60) - min(t, 60))` with weight `w
/// = 1 / (1 + min(t, 60) / 15)` (deep losses matter less), minimized by projected Levenberg-Marquardt on the exact Jacobian
/// (forward-mode [`Dual`]) within `p` in `[-0.9999, 0.9999]` and `q` in `[-1, 0.9999]`.
/// Past roughly 90 m (at 48 kHz) the optimum sits on `q = -1`, a zero at Nyquist, so the
/// bound is part of the model. The procedure is `python/air/ift.py::lm`.
#[thermite::no_panic]
pub fn air_fit(n: usize, cosw: &[f64], target: &[f64], start: (f64, f64)) -> (f64, f64) {
    const LO: [f64; 2] = [-0.9999, -1.0];
    const HI: [f64; 2] = [0.9999, 0.9999];
    let clamp = |v: [f64; 2]| [v[0].clamp(LO[0], HI[0]), v[1].clamp(LO[1], HI[1])];
    let nf = n as f64;
    let mut x = clamp([start.0, start.1]);
    let mut lam = 1e-3;
    let (mut cost, mut g, mut a) = fit_eval(nf, x, cosw, target);
    for _ in 0..200 {
        // A coordinate on its bound is held unless the gradient points inward by more
        // than rounding. At `q = -1` every residual's `q` slope is exactly zero (the
        // zero folds back onto the unit circle), so there `g_q` is pure rounding noise
        // and `J^T J` has no `q` curvature: freeing `q` on a noise sign sends it far
        // inward, and the fit zigzags instead of converging.
        let noise = 1e-12 * (1.0 + cost);
        let free = [0, 1].map(|i| !((x[i] <= LO[i] && g[i] > -noise) || (x[i] >= HI[i] && g[i] < noise)));
        let (xn, cn, gn, an) = loop {
            let d = |i: usize| a[i][i] + lam * (a[i][i] + 1e-12);
            let mut step = match free {
                [true, true] => {
                    let (d0, d1) = (d(0), d(1));
                    let det = d0 * d1 - a[0][1] * a[1][0];
                    [-(g[0] * d1 - a[0][1] * g[1]) / det, -(d0 * g[1] - a[1][0] * g[0]) / det]
                }
                [true, false] => [-g[0] / d(0), 0.0],
                [false, true] => [0.0, -g[1] / d(1)],
                [false, false] => [0.0, 0.0],
            };
            // A coordinate stepping past its bound stops on it. The other is re-solved
            // for that move, or the clipped step is not a damped Newton step and the
            // fit stalls short of the constrained optimum.
            for i in 0..2 {
                let o = 1 - i;
                let to = (x[i] + step[i]).clamp(LO[i], HI[i]);
                if to != x[i] + step[i] {
                    step[i] = to - x[i];
                    if free[o] {
                        step[o] = -(g[o] + a[o][i] * step[i]) / d(o);
                    }
                    break;
                }
            }
            let xn = clamp([x[0] + step[0], x[1] + step[1]]);
            let (cn, gn, an) = fit_eval(nf, xn, cosw, target);
            if cn <= cost {
                break (xn, cn, gn, an);
            }
            lam *= 10.0;
            if lam > 1e12 {
                return (x[0], x[1]);
            }
        };
        let done = cost - cn <= 1e-14 * (1.0 + cost);
        (x, cost, g, a) = (xn, cn, gn, an);
        lam = (lam / 10.0).max(1e-12);
        if done {
            break;
        }
    }
    (x[0], x[1])
}

/// Air absorption as a table of [`AirFilter`] coefficients over log distance, fitted
/// once for one sample rate and one (temperature, humidity, pressure), for `N`
/// identical first-order pole-zero sections (`N` in `2..=4`, default 3).
///
/// Per entry, the sections are fitted by [`air_fit`] to ISO 9613-1's loss at
/// [`FIT_POINTS`](Self::FIT_POINTS) log-spaced frequencies from 40 Hz to 20 kHz (or 0.45
/// of the sample rate), each fit warm-started from the nearer entry's result
/// (continuation from `(p, q) = (0.2, -0.2)` at the shortest distance), so the
/// coefficients follow one smooth branch along distance. Entries store `(p, b0)`, which
/// lookups interpolate linearly in `ln d`, and `b1 = 1 - p - b0` keeps unity DC through any
/// interpolation. An entry whose interpolated path from its predecessor would brighten
/// any fit frequency (response capped at [`LOSS_CAP`](Self::LOSS_CAP), checked at 16
/// steps per interval) is replaced by that predecessor, so a farther source is never
/// brighter (a safeguard: a dense check of 601 distances from 1 to 2000 m at 20 C, 50%
/// found no such case).
///
/// Building is init-time work (64 small fits): on a weather change, build the new table
/// off the audio thread and crossfade the lookups with [`blend_from`](Self::blend_from).
#[derive(Debug, Clone)]
pub struct AirTable<const N: usize = 3> {
    rate: f64,
    p64: Vec<f64>,
    b064: Vec<f64>,
    /// `f32` copies for `f32` lanes.
    p32: Vec<f32>,
    b032: Vec<f32>,
    ln_min: f64,
    /// Entries per unit of `ln(distance)`.
    scale: f64,
}

/// Lane element types an [`AirTable`] keeps a lookup copy for (`f32` and `f64`).
pub trait AirElement: FloatElement {
    /// `(p, b0, ln(MIN_DISTANCE), entries per unit ln d)` in this element type.
    #[doc(hidden)]
    fn columns<const N: usize>(table: &AirTable<N>) -> (&[Self], &[Self], Self, Self);
}

#[thermite::no_panic_all]
impl AirElement for f32 {
    #[inline(always)]
    fn columns<const N: usize>(table: &AirTable<N>) -> (&[Self], &[Self], Self, Self) {
        (&table.p32, &table.b032, table.ln_min as f32, table.scale as f32)
    }
}

#[thermite::no_panic_all]
impl AirElement for f64 {
    #[inline(always)]
    fn columns<const N: usize>(table: &AirTable<N>) -> (&[Self], &[Self], Self, Self) {
        (&table.p64, &table.b064, table.ln_min, table.scale)
    }
}

#[thermite::no_panic_all]
impl<const N: usize> AirTable<N> {
    /// Shortest tabulated distance (m). Below it, the first entry holds.
    pub const MIN_DISTANCE: f64 = 0.25;
    /// Longest tabulated distance (m). Beyond it, the last entry holds.
    pub const MAX_DISTANCE: f64 = 2000.0;
    /// Number of entries (log-spaced).
    pub const ENTRIES: usize = 64;
    /// Losses are capped here (dB) in the fit: deeper is inaudible.
    pub const LOSS_CAP: f64 = LOSS_CAP;
    /// Number of fit frequencies.
    pub const FIT_POINTS: usize = 140;
    /// Lowest fit frequency (Hz).
    pub const FIT_LOW: f64 = 40.0;

    /// The frequencies (Hz) the fit uses at sample rate `rate`: [`FIT_POINTS`](Self::FIT_POINTS)
    /// log-spaced from [`FIT_LOW`](Self::FIT_LOW) to `min(20 kHz, 0.45 rate)`.
    #[may_panic]
    pub fn fit_frequencies(rate: f64) -> Vec<f64> {
        let top = 20_000f64.min(0.45 * rate);
        let span = (top / Self::FIT_LOW).scalar_ln();
        (0..Self::FIT_POINTS)
            .map(|i| Self::FIT_LOW * (span * i as f64 / (Self::FIT_POINTS - 1) as f64).scalar_exp())
            .collect()
    }

    /// The distance (m) of entry `i`.
    pub fn entry_distance(i: usize) -> f64 {
        let ln_min = Self::MIN_DISTANCE.scalar_ln();
        let span = Self::MAX_DISTANCE.scalar_ln() - ln_min;
        (ln_min + span * i as f64 / (Self::ENTRIES - 1) as f64).scalar_exp()
    }

    /// The table for sample rate `rate` and air at `temp_c` (C), `rh` (%), `kpa` (kPa).
    #[may_panic]
    pub fn new(rate: f64, temp_c: f64, rh: f64, kpa: f64) -> Self {
        const { assert!(N >= 2 && N <= 4, "AirTable supports 2 to 4 sections") };
        let n = Self::ENTRIES;
        let ln_min = Self::MIN_DISTANCE.scalar_ln();
        let span = Self::MAX_DISTANCE.scalar_ln() - ln_min;
        let freqs = Self::fit_frequencies(rate);
        let alpha: Vec<f64> = freqs.iter().map(|&f| iso9613_alpha(f, temp_c, rh, kpa)).collect();
        let cosw: Vec<f64> = freqs
            .iter()
            .map(|&f| (core::f64::consts::TAU * f / rate).scalar_cos())
            .collect();
        let mut target = alpha.clone();
        let (mut p64, mut b064) = (Vec::with_capacity(n), Vec::with_capacity(n));
        let mut x = (0.2, -0.2);
        for i in 0..n {
            let d = Self::entry_distance(i);
            for (t, &a) in target.iter_mut().zip(&alpha) {
                *t = a * d;
            }
            x = air_fit(N, &cosw, &target, x);
            let c = AirCoefs::from_pole_zero(x.0, x.1);
            p64.push(c.p);
            b064.push(c.b0);
        }
        for i in 1..n {
            let a = AirCoefs {
                p: p64[i - 1],
                b0: b064[i - 1],
            };
            let b = AirCoefs { p: p64[i], b0: b064[i] };
            if !Self::darkens(a, b, &cosw) {
                (p64[i], b064[i]) = (a.p, a.b0);
            }
        }
        let mut table = Self {
            rate,
            p32: Vec::new(),
            b032: Vec::new(),
            p64,
            b064,
            ln_min,
            scale: (n - 1) as f64 / span,
        };
        table.p32 = table.p64.iter().map(|&v| v as f32).collect();
        table.b032 = table.b064.iter().map(|&v| v as f32).collect();
        table
    }

    /// Whether the linear path from `a` to `b` never lowers the capped loss at any of
    /// `cosw`, checked at 16 steps.
    fn darkens(a: AirCoefs<f64>, b: AirCoefs<f64>, cosw: &[f64]) -> bool {
        const STEPS: usize = 16;
        for &c in cosw {
            let mut prev = section_loss_cos(N, a, c).min(LOSS_CAP);
            for j in 1..=STEPS {
                let cur = section_loss_cos(N, AirCoefs::lerp(a, b, j as f64 / STEPS as f64), c).min(LOSS_CAP);
                if cur < prev - 1e-9 {
                    return false;
                }
                prev = cur;
            }
        }
        true
    }

    /// The sample rate the table was fitted for.
    pub fn rate(&self) -> f64 {
        self.rate
    }

    /// Entry `i`'s coefficients.
    #[may_panic]
    pub fn entry(&self, i: usize) -> AirCoefs<f64> {
        AirCoefs {
            p: self.p64[i],
            b0: self.b064[i],
        }
    }

    /// Entry-wise `(1 - t) a + t b` of two tables for the same sample rate (`t` in `[0,
    /// 1]`): a crossfade between weather conditions. See [`blend_from`](Self::blend_from).
    #[may_panic]
    pub fn blend(a: &Self, b: &Self, t: f64) -> Self {
        let mut out = a.clone();
        out.blend_from(a, b, t);
        out
    }

    /// Sets this table to `(1 - t) a + t b` entry-wise, without allocating, so it can run
    /// on the audio thread while `t` moves from 0 to 1 over a transition (a few blocks
    /// to seconds). `t = 0` gives `a` and `t = 1` gives `b` exactly. Both tables must be
    /// for the same sample rate.
    #[may_panic]
    pub fn blend_from(&mut self, a: &Self, b: &Self, t: f64) {
        assert!(
            a.rate == b.rate && self.rate == a.rate,
            "blended air tables need the same sample rate"
        );
        let t = t.clamp(0.0, 1.0);
        for i in 0..Self::ENTRIES {
            let c = AirCoefs::lerp(a.entry(i), b.entry(i), t);
            (self.p64[i], self.b064[i]) = (c.p, c.b0);
            (self.p32[i], self.b032[i]) = (c.p as f32, c.b0 as f32);
        }
    }

    /// The coefficients at distance `r` (m), interpolated linearly in `ln r`.
    pub fn coefs_scalar(&self, r: f64) -> AirCoefs<f64> {
        let u = ((r.max(1e-9).scalar_ln() - self.ln_min) * self.scale).clamp(0.0, (Self::ENTRIES - 1) as f64);
        let i = (u as usize).min(Self::ENTRIES - 2);
        let t = u - i as f64;
        // `new` fills ENTRIES entries and `i + 1 < ENTRIES`.
        let at = |k: usize| AirCoefs {
            p: self.p64.get(k).copied().unwrap_or(0.0),
            b0: self.b064.get(k).copied().unwrap_or(0.0),
        };
        let (a, b) = (at(i), at(i + 1));
        AirCoefs {
            p: a.p + t * (b.p - a.p),
            b0: a.b0 + t * (b.b0 - a.b0),
        }
    }

    /// [`coefs_scalar`](Self::coefs_scalar) for one distance per lane (`f32` or `f64`
    /// lanes): four gathers and two lerps.
    #[inline(always)]
    #[may_panic]
    pub fn coefs_p<V, P>(&self, r: V) -> AirCoefs<V>
    where
        V: FloatVectorWithBits + TranscendentalMathWithPolicy,
        V::Element: AirElement,
        P: Policy,
        <V::Bits as GenericVector>::Element: NumCast,
        V::Bits: VectorIndices<V>,
    {
        let (pt, bt, ln_min, scale) = V::Element::columns(self);
        let last = <V::Element as FloatElement>::from_int((Self::ENTRIES - 1) as thermite::LargeInt);
        let tiny: V = thermite::const_splat!(ratio <V::Element>: 1 / 1_000_000_000);
        let u = ((r.max(tiny).ln_p::<P>() - V::splat(ln_min)) * V::splat(scale))
            .max(V::ZERO)
            .min(V::splat(last));
        let top = V::splat(last - V::Element::ONE);
        let i = u.floor().min(top);
        // A NaN distance fails both compares and reads entry 0 (its coefficients come
        // out NaN through `t`), whatever `max` / `min` do with a NaN.
        let i = (i.cmp_ge(V::ZERO) & i.cmp_le(top)).select(i, V::ZERO);
        let t = u - i;
        let idx = i.cast::<V::Bits>();
        let (p_lo, p_hi) = (V::gather(pt, idx), V::gather(&pt[1..], idx));
        let (b_lo, b_hi) = (V::gather(bt, idx), V::gather(&bt[1..], idx));
        AirCoefs {
            p: (p_hi - p_lo).mul_adde(t, p_lo),
            b0: (b_hi - b_lo).mul_adde(t, b_lo),
        }
    }
}

/// Air absorption per lane: `N` identical first-order pole-zero sections in series,
/// `[(b0 + b1 z^-1) / (1 - p z^-1)]^N` with `b1 = 1 - p - b0` (unity DC), coefficients
/// from [`AirTable::coefs_p`] (default: bypass). Each section runs in direct form I as
/// `y = b0 x + (p y[-1] + b1 x[-1])`, so only one FMA per section waits on the input.
/// The state is the last input and each section's last output (the next section's last
/// input). [`ramp`](Self::ramp) moves `(p, b0, b1)` linearly across a block, landing on
/// the target exactly: every section stays stable (`|p| < 1` at both ends, so along the
/// ramp) and unity DC holds throughout, as both are linear in the coefficients.
#[derive(Debug, Clone, Copy)]
pub struct AirFilter<V, const N: usize = 3> {
    p: V,
    b0: V,
    b1: V,
    step: [V; 3],
    target: [V; 3],
    left: usize,
    x1: V,
    s: [V; N],
}

#[thermite::no_panic_all]
impl<V: FloatVector, const N: usize> Default for AirFilter<V, N> {
    #[inline(always)]
    fn default() -> Self {
        Self::new(AirCoefs::bypass_v())
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector, const N: usize> AirFilter<V, N> {
    /// A filter at rest with coefficients `c`. `N` must be 2 to 4 (checked at compile
    /// time).
    #[inline(always)]
    pub fn new(c: AirCoefs<V>) -> Self {
        const { assert!(N >= 2 && N <= 4, "AirFilter supports 2 to 4 sections") };
        let b1 = c.b1();
        Self {
            p: c.p,
            b0: c.b0,
            b1,
            step: [V::ZERO; 3],
            target: [c.p, c.b0, b1],
            left: 0,
            x1: V::ZERO,
            s: [V::ZERO; N],
        }
    }

    /// The current coefficients.
    #[inline(always)]
    pub fn coefs(&self) -> AirCoefs<V> {
        AirCoefs { p: self.p, b0: self.b0 }
    }

    /// Moves the coefficients to `target` over the next `frames` samples (immediately for
    /// `frames = 0`).
    #[inline(always)]
    pub fn ramp(&mut self, target: AirCoefs<V>, frames: usize) {
        self.target = [target.p, target.b0, target.b1()];
        if frames == 0 {
            [self.p, self.b0, self.b1] = self.target;
            self.left = 0;
            return;
        }
        let n = V::splat(<V::Element as FloatElement>::from_int(frames as thermite::LargeInt));
        let cur = [self.p, self.b0, self.b1];
        for k in 0..3 {
            self.step[k] = (self.target[k] - cur[k]) / n;
        }
        self.left = frames;
    }

    /// Clears the signal state, keeping the coefficients and any ramp in progress.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.x1 = V::ZERO;
        self.s = [V::ZERO; N];
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector, const N: usize> Node<V> for AirFilter<V, N> {
    // Per section, `p y[-1]` then `b0 x` chain two FMAs on the section's own state.
    const LATENCY: usize = 8;
    const FMA_OPS: usize = 3 * N;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        if self.left > 0 {
            self.left -= 1;
            if self.left == 0 {
                [self.p, self.b0, self.b1] = self.target;
            } else {
                self.p += self.step[0];
                self.b0 += self.step[1];
                self.b1 += self.step[2];
            }
        }
        let mut x = x;
        let mut x_prev = self.x1;
        self.x1 = x;
        for k in 0..N {
            let y_prev = self.s[k];
            let y = flush::<V, P>(self.b0.mul_adde(x, self.p.mul_adde(y_prev, self.b1 * x_prev)));
            x_prev = y_prev;
            self.s[k] = y;
            x = y;
        }
        x
    }

    #[inline(always)]
    fn reset(&mut self) {
        AirFilter::reset(self);
    }
}

/// Three-band gain EQ per lane: `y = gL lo + gM mid + gH hi` with `lo = LP_a(x)`, `mid =
/// LP_b(x) - LP_a(x)`, `hi = x - LP_b(x)` (one-pole lowpasses at fixed crossovers), i.e.
/// `y = gH x + (gM - gH) LP_b(x) + (gL - gM) LP_a(x)`. The bands sum to `x` exactly
/// (equal gains are transparent), and the filter state does not depend on the gains,
/// so gains ramp per sample with no crossfade. Carries occlusion, transmission and
/// frequency-dependent directivity (the bands of Steam Audio's 3-band direct effect,
/// at 800 Hz / 8 kHz, with a cheaper structure).
#[derive(Debug, Clone, Copy)]
pub struct TriBand<V> {
    a: V,
    b: V,
    la: V,
    lb: V,
    /// Low, mid, high gains.
    pub gains: [V; 3],
    step: [V; 3],
    left: usize,
}

#[thermite::no_panic_all]
impl<V: TranscendentalMathWithPolicy> TriBand<V> {
    /// Crossovers `low` and `high` (Hz) at sample rate `rate`, unity gains.
    #[inline(always)]
    pub fn new(rate: V::Element, low: V::Element, high: V::Element) -> Self {
        let a = (V::splat(low / rate) * V::TAU).neg().exp();
        let b = (V::splat(high / rate) * V::TAU).neg().exp();
        Self {
            a,
            b,
            la: V::ZERO,
            lb: V::ZERO,
            gains: [V::ONE; 3],
            step: [V::ZERO; 3],
            left: 0,
        }
    }

    /// Moves the band gains to `target` over the next `frames` samples.
    #[inline(always)]
    pub fn ramp(&mut self, target: [V; 3], frames: usize) {
        if frames == 0 {
            self.gains = target;
            self.left = 0;
            return;
        }
        let n = V::splat(<V::Element as FloatElement>::from_int(frames as thermite::LargeInt));
        for k in 0..3 {
            self.step[k] = (target[k] - self.gains[k]) / n;
        }
        self.left = frames;
    }

    /// Clears the signal state, keeping the gains and any ramp in progress.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.la = V::ZERO;
        self.lb = V::ZERO;
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> Node<V> for TriBand<V> {
    const LATENCY: usize = 4;
    const FMA_OPS: usize = 5;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        if self.left > 0 {
            for k in 0..3 {
                self.gains[k] += self.step[k];
            }
            self.left -= 1;
        }
        self.la = flush::<V, P>(self.a.mul_adde(self.la - x, x));
        self.lb = flush::<V, P>(self.b.mul_adde(self.lb - x, x));
        let [gl, gm, gh] = self.gains;
        (gl - gm).mul_adde(self.la, (gm - gh).mul_adde(self.lb, gh * x))
    }

    #[inline(always)]
    fn reset(&mut self) {
        self.la = V::ZERO;
        self.lb = V::ZERO;
    }
}

/// A first-order directivity pattern `|(1 - w) + w cos|^p` (`w = 0` omni, `1/2`
/// cardioid, `1` figure-eight, `p` sharpens), for `cos` the cosine between the source's
/// facing and the direction to the listener.
#[inline(always)]
#[thermite::no_panic]
pub fn directivity_p<V, P>(cos: V, w: V::Element, p: V::Element) -> V
where
    V: TranscendentalMathWithPolicy,
    P: Policy,
{
    if p == V::Element::ZERO {
        // `x^0 = 1`, also at `x = 0` (as Steam Audio).
        return V::ONE;
    }
    let base = V::splat(w).mul_adde(cos, V::splat(V::Element::ONE - w)).abs();
    let tiny: V = thermite::const_splat!(ratio <V::Element>: 1 / 1_000_000_000);
    let g = (base.max(tiny).ln_p::<P>() * V::splat(p)).exp_p::<P>();
    base.cmp_lt(tiny).select(V::ZERO, g)
}

/// Per-degree gains spreading a point source uniformly over a spherical cap of
/// half-angle `theta` around its direction, with `cos_cap = cos(theta)`: entry `l` (for
/// `l <= L`, the array being sized `N` because `L + 1` is not a const argument) scales
/// degree `l` of the source's encoding.
///
/// By the Funk-Hecke theorem a zonal (rotationally symmetric) spread `f` multiplies
/// degree `l` by `$2\pi \int_{-1}^{1} f(t) P_\ell(t)\,dt$`. The uniform cap of solid
/// angle `$2\pi (1 - x)$` (`x = cos_cap`) gives
///
/// ```math
/// g_\ell = \frac{1}{1 - x} \int_x^1 P_\ell(t)\,dt = \frac{P_{\ell-1}(x) - P_{\ell+1}(x)}{(2\ell + 1)(1 - x)}, \qquad g_0 = 1,
/// ```
///
/// which is 1 for a point (`x -> 1`) and 0 above degree 0 for the whole sphere
/// (`x = -1`). Caps with `$1 - x < 0.012 / (L (L + 1))$` return all ones (2.6 degrees
/// at order 3): the largest omitted change, `$L (L + 1)(1 - x) / 4$`, then stays under
/// 0.3% (0.03 dB) at any order, and the formula's cancellation near `x = 1` is avoided.
///
/// With `energy`, all gains are scaled by
/// `$\sqrt{(L + 1)^2 / \sum_\ell (2\ell + 1) g_\ell^2}$` so the spread source keeps a
/// point source's energy (the encoding's power summed over the sphere is
/// `$\sum_\ell (2\ell + 1) g_\ell^2$` up to a constant). Without it, the cap is coherent
/// and loses level as it widens.
#[inline(always)]
#[thermite::no_panic]
pub fn cap_gains<V: FloatVector, const L: usize, const N: usize>(cos_cap: V, energy: bool) -> [V; N]
where
    V::Element: FloatElement,
{
    const { assert!(N == (L + 1) * (L + 1) && L <= 16, "N must be (L + 1)^2, L at most 16") };
    let x = cos_cap.max(V::splat(V::Element::ONE).neg()).min(V::ONE);
    let one_minus = V::ONE - x;
    // Legendre P_0 .. P_{L+1} by Bonnet's recurrence.
    let mut prev = V::ONE;
    let mut cur = x;
    let mut legendre = [V::ZERO; 18];
    legendre[0] = V::ONE;
    legendre[1] = x;
    for n in 1..=L {
        let nf = V::splat(<V::Element as FloatElement>::from_int(n as thermite::LargeInt));
        let next = (V::splat(<V::Element as FloatElement>::from_int(
            (2 * n + 1) as thermite::LargeInt,
        )) * x
            * cur
            - nf * prev)
            / (nf + V::ONE);
        prev = cur;
        cur = next;
        legendre[n + 1] = cur;
    }
    let threshold = <V::Element as FloatElement>::from_ratio(12, 1000 * (L * (L + 1)).max(1) as thermite::LargeInt);
    let point = one_minus.cmp_lt(V::splat(threshold));
    let safe = point.select(V::ONE, one_minus);
    let mut g = [V::ZERO; N];
    g[0] = V::ONE;
    for l in 1..=L {
        let two_l1 = V::splat(<V::Element as FloatElement>::from_int(
            (2 * l + 1) as thermite::LargeInt,
        ));
        let v = (legendre[l - 1] - legendre[l + 1]) / (two_l1 * safe);
        g[l] = point.select(V::ONE, v);
    }
    if energy {
        let mut sum = V::ZERO;
        for (l, gl) in g.iter().enumerate().take(L + 1) {
            let w = V::splat(<V::Element as FloatElement>::from_int(
                (2 * l + 1) as thermite::LargeInt,
            ));
            sum = (w * *gl).mul_adde(*gl, sum);
        }
        let full = V::splat(<V::Element as FloatElement>::from_int(
            ((L + 1) * (L + 1)) as thermite::LargeInt,
        ));
        let s = (full / sum).sqrt();
        for gl in g.iter_mut().take(L + 1) {
            *gl *= s;
        }
    }
    g
}

/// Inside-the-head spread: the cap cosine for [`cap_gains`] of a source at distance `r`
/// within `r_in` (about a head radius) of the listener, `2 r / r_in - 1` clamped to
/// `[-1, 1]`, combined with the source's own cap `cos_cap` (the wider wins). The cap's
/// solid angle `2 pi (1 - x)` then grows linearly from a point at `r_in` to the whole
/// sphere at `r = 0`, so as a source passes through the head its direction fades
/// continuously into the omnidirectional (degree 0) part: no jump, and nothing depends
/// on the undefined direction at `r = 0`. This is a B-format "interior effect": inside a
/// radius the directional channels fade out and W grows as `r -> 0`. The
/// linear-in-solid-angle shape is not a published law.
#[inline(always)]
#[thermite::no_panic]
pub fn inside_cap<V: FloatVector>(r: V, r_in: V::Element, cos_cap: V) -> V {
    let two_over = V::splat((V::Element::ONE + V::Element::ONE) / r_in);
    let x = r
        .mul_sube(two_over, V::ONE)
        .max(V::splat(V::Element::ONE).neg())
        .min(V::ONE);
    x.min(cos_cap)
}
