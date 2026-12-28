//! Octave-band loop absorption for delay networks: the two-stage attenuation filter of
//! Valimaki, Prawda and Schlecht ("Two-stage attenuation filter for artificial
//! reverberation", IEEE SPL 31, 2024), lanes = lines.
//!
//! A line of `m` samples must attenuate by `m gamma_dB(w)` per pass, `gamma_dB = -60 /
//! (fs T60(w))` (Prawda, Schlecht, Valimaki, DAFx 2019, Eq. 3-4). Stage 1 is the shelf
//! pair of [`Fdn::set_decay`](super::fdn::Fdn::set_decay): DC gain from the lowest band's decay,
//! Nyquist gain from the highest band's, the median band decay between (crossovers at the
//! geometric means of the two outer band pairs). Stage 2 is an octave graphic EQ of
//! peak filters (Valimaki and Liski, "Accurate cascade graphic equalizer", IEEE SPL
//! 24(2), 2017, and the authors' `aceq.m` / `pareq.m`) correcting the residual. Peak
//! filters have unit gain at DC and Nyquist, so stage 1 stays exact there.
//!
//! The design, per line (constants from `aceq.m`):
//! - command frequencies `16000 / 2^(9 - k)` Hz
//! - design points at the centres and the geometric means between them (target there:
//!   the mean of the neighbours' dB)
//! - bandwidths `1.5 w_k` with the near-Nyquist corrections `0.93`, `0.78` on bands 8
//!   and 9 and `0.76 w_10` on band 10 (1-based)
//! - band-edge gain `0.3` of the peak dB
//! - an interaction matrix of each band at a 19 dB prototype
//! - one least squares solve, then one more with each band's matrix column rebuilt at
//!   its own gain.

use thermite::const_splat;
use thermite::math::policy::Policy;
use thermite::math::{ScalarMath, TranscendentalMath};
use thermite::prelude::*;

use super::{Section, absorption, shelves};
use thermite_dsp::math::flush;
use thermite_dsp::node::Node;

/// Octave bands of the graphic EQ.
pub const OCTAVE_BANDS: usize = 10;

/// Design points: band centres and the geometric means between neighbours.
const POINTS: usize = 2 * OCTAVE_BANDS - 1;

/// Octave band centres in Hz, `16000 / 2^(9 - k)`: 31.25, 62.5, ..., 16000 (`aceq.m`).
#[inline(always)]
#[thermite::no_panic]
pub fn octave_centers<E: FloatElement>() -> [E; OCTAVE_BANDS] {
    let mut c = [E::ZERO; OCTAVE_BANDS];
    for (k, v) in c.iter_mut().enumerate() {
        *v = const { E::ConstInt::<16_000>::VALUE } / E::from_int(1 << (9 - k));
    }
    c
}

/// Bands whose centre lies below `0.4 fs` (all ten from 40 kHz up). The rest are left
/// flat.
#[inline(always)]
#[thermite::no_panic]
pub fn active_bands<E: FloatElement>(sample_rate: u32) -> usize {
    let fs = E::from_int(sample_rate as thermite::LargeInt);
    octave_centers::<E>()
        .iter()
        .take_while(|&&f| f * const { E::ConstInt::<5>::VALUE } < fs * const { E::ConstInt::<2>::VALUE })
        .count()
}

/// One peak filter as a second-order section in transposed direct form II (`a0 = 1`),
/// with its design parameters kept for an accurate magnitude.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Biquad<V> {
    pub(crate) b0: V,
    pub(crate) b1: V,
    pub(crate) b2: V,
    pub(crate) a1: V,
    pub(crate) a2: V,
    pub(crate) s1: V,
    pub(crate) s2: V,
    /// Centre `w0`, and `G beta`, `beta` of the Orfanidis design (both 0: identity).
    w0: V,
    g_beta: V,
    beta: V,
}

#[thermite::no_panic_all]
impl<V: FloatVector> Biquad<V> {
    pub(crate) const IDENTITY: Self = Self {
        b0: V::ONE,
        b1: V::ZERO,
        b2: V::ZERO,
        a1: V::ZERO,
        a2: V::ZERO,
        s1: V::ZERO,
        s2: V::ZERO,
        w0: V::ZERO,
        g_beta: V::ZERO,
        beta: V::ZERO,
    };

    #[inline(always)]
    pub(crate) fn tick<P: Policy>(&mut self, x: V) -> V {
        let y = self.b0.mul_adde(x, self.s1);
        self.s1 = flush::<V, P>(self.b1.mul_adde(x, self.a1.nmul_adde(y, self.s2)));
        self.s2 = flush::<V, P>(self.b2.mul_adde(x, -(self.a2 * y)));
        y
    }
}

/// `|H(e^jw)|^2` of a first-order section, as `|b0 + b1 e^-jw|^2 / |1 + a1 e^-jw|^2` in
/// rectangular form (no cancellation of squares near DC).
#[inline(always)]
pub(crate) fn section_power<V: TranscendentalMath>(s: &Section<V>, w: V) -> V {
    let (sin, cos) = w.sin_cos();
    let (nr, ni) = (s.b1.mul_adde(cos, s.b0), s.b1 * sin);
    let (dr, di) = (s.a1.mul_adde(cos, V::ONE), s.a1 * sin);
    nr.mul_adde(nr, ni * ni) / dr.mul_adde(dr, di * di)
}

/// `10 log10(power)`.
#[inline(always)]
pub(crate) fn power_db<V: TranscendentalMath>(power: V) -> V {
    let ten: V = const_splat!(int <V::Element>: 10);
    power.ln() * (ten / V::LN_10)
}

#[thermite::no_panic_all]
impl<V: TranscendentalMath> Biquad<V> {
    /// Orfanidis peak filter (`pareq.m`): centre `w0`, bandwidth `bw` (radians per
    /// sample), peak gain `gain_db` per lane, gain `0.3 gain_db` at the band edges. Unit
    /// gain at DC and Nyquist. A lane whose gain rounds to 1 is the identity.
    #[inline(always)]
    pub(crate) fn peak(w0: V, bw: V, gain_db: V) -> Self {
        let per_db: V = const_splat!(ratio <V::Element>: 1 / 20);
        let edge: V = const_splat!(ratio <V::Element>: 3 / 10);
        let g = (gain_db * per_db * V::LN_10).exp();
        let gb = (gain_db * edge * per_db * V::LN_10).exp();
        let (g2, gb2) = (g * g, gb * gb);
        let t = (bw * V::HALF).tan();
        // Gains rounding to 1 (|gain_db| near 0) would divide 0 by 0.
        let flat = (g2 - gb2).cmp_eq(V::ZERO);
        let beta = flat.select(t, ((gb2 - V::ONE).abs() / (g2 - gb2).abs()).sqrt() * t);
        let r = V::ONE / (V::ONE + beta);
        let c = -(V::TWO * w0.cos()) * r;
        Self {
            b0: flat.select(V::ONE, g.mul_adde(beta, V::ONE) * r),
            b1: flat.select(V::ZERO, c),
            b2: flat.select(V::ZERO, g.nmul_adde(beta, V::ONE) * r),
            a1: flat.select(V::ZERO, c),
            a2: flat.select(V::ZERO, (V::ONE - beta) * r),
            s1: V::ZERO,
            s2: V::ZERO,
            w0,
            g_beta: flat.select(V::ZERO, g * beta),
            beta: flat.select(V::ZERO, beta),
        }
    }

    /// `|H(e^jw)|^2`. With `N(z) = (1 - 2 cos w0 z^-1 + z^-2) + G beta (1 - z^-2)` (and `D`
    /// the same with `beta`), `|N|^2 = 4 (cos w - cos w0)^2 + 4 (G beta sin w)^2`, and
    /// `cos w - cos w0 = -2 sin((w + w0) / 2) sin((w - w0) / 2)` has no cancellation.
    #[inline(always)]
    pub(crate) fn power(&self, w: V) -> V {
        let d = V::TWO * ((w + self.w0) * V::HALF).sin() * ((w - self.w0) * V::HALF).sin();
        let s = w.sin();
        let (n, m) = (self.g_beta * s, self.beta * s);
        let den = d.mul_adde(d, m * m);
        den.cmp_eq(V::ZERO).select(V::ONE, d.mul_adde(d, n * n) / den)
    }

    /// Response in dB at `w`.
    #[inline(always)]
    fn db(&self, w: V) -> V {
        power_db(self.power(w))
    }
}

/// Least squares `min |B g - r|` for the leading `bands` columns and `points` rows, per
/// lane, by the normal equations (`B^T B` is symmetric positive definite: elimination
/// without pivoting).
#[inline(always)]
fn least_squares<V: FloatVector>(
    b: &[[V; OCTAVE_BANDS]; POINTS],
    r: &[V; POINTS],
    bands: usize,
    points: usize,
) -> [V; OCTAVE_BANDS] {
    let mut m = [[V::ZERO; OCTAVE_BANDS]; OCTAVE_BANDS];
    let mut g = [V::ZERO; OCTAVE_BANDS];
    for i in 0..bands {
        for j in 0..bands {
            let mut s = V::ZERO;
            for p in 0..points {
                s = b[p][i].mul_adde(b[p][j], s);
            }
            m[i][j] = s;
        }
        let mut s = V::ZERO;
        for p in 0..points {
            s = b[p][i].mul_adde(r[p], s);
        }
        g[i] = s;
    }
    for c in 0..bands {
        let inv = V::ONE / m[c][c];
        for row in c + 1..bands {
            let f = m[row][c] * inv;
            for k in c..bands {
                m[row][k] = f.nmul_adde(m[c][k], m[row][k]);
            }
            g[row] = f.nmul_adde(g[c], g[row]);
        }
    }
    for c in (0..bands).rev() {
        let mut s = g[c];
        for k in c + 1..bands {
            s = m[c][k].nmul_adde(g[k], s);
        }
        g[c] = s / m[c][c];
    }
    g
}

/// The two-stage absorption of lines of `m` samples (per lane) for octave decay times
/// `rt` (seconds, bands of [`octave_centers`], bands from [`active_bands`] up
/// ignored): the stage-1 (low, high) shelves and the stage-2 peak filters (the first
/// `active_bands` used), all with zero state.
///
/// # Panics
///
/// If fewer than two bands are active (sample rates under 160 Hz).
#[inline(always)]
pub(crate) fn octave_absorption<V: TranscendentalMath>(
    m: V,
    sample_rate: u32,
    rt: &[V::Element; OCTAVE_BANDS],
) -> (Section<V>, Section<V>, [Biquad<V>; OCTAVE_BANDS]) {
    let a = active_bands::<V::Element>(sample_rate);
    assert!(a >= 2, "two or more octave bands below 0.4 fs");
    let e = |n: i64| V::Element::from_int(n);
    let fse = e(sample_rate as i64);
    let fs = V::splat(fse);
    let fc = octave_centers::<V::Element>();

    // Stage 1: shelves to the outer bands around the median decay.
    let mut sorted = [V::Element::ZERO; OCTAVE_BANDS];
    sorted[..a].copy_from_slice(&rt[..a]);
    for i in 1..a {
        let mut j = i;
        while j > 0 && sorted[j - 1] > sorted[j] {
            sorted.swap(j - 1, j);
            j -= 1;
        }
    }
    let median = if a % 2 == 1 {
        sorted[a / 2]
    } else {
        (sorted[a / 2 - 1] + sorted[a / 2]) * const { <V::Element as FloatElement>::ConstRatio::<1, 2>::VALUE }
    };
    let xover = [
        <V::Element as FloatElement>::sqrt(fc[0] * fc[1]),
        <V::Element as FloatElement>::sqrt(fc[a - 2] * fc[a - 1]),
    ];
    let (lo, hi) = absorption(m, fs, [rt[0], median, rt[a - 1]], xover);
    let sixty = e(-60);
    let floor_db: V = const_splat!(int <V::Element>: -174);
    let mut target = [V::ZERO; OCTAVE_BANDS];
    for k in 0..a {
        // Held to the gain limit of `absorption`, finite for any `rt`.
        target[k] = (m * V::splat(sixty / (fse * rt[k]))).max(floor_db);
    }
    let bands = octave_peaks(sample_rate, &target, &lo, &hi);
    (lo, hi, bands)
}

/// Stage 2 of the design: peak filters (the first [`active_bands`]) correcting what
/// the stage-1 shelves `lo`, `hi` leave of `target` (dB per lane at the band centres,
/// and between centres the mean of the neighbours).
#[inline(always)]
fn octave_peaks<V: TranscendentalMath>(
    sample_rate: u32,
    target: &[V; OCTAVE_BANDS],
    lo: &Section<V>,
    hi: &Section<V>,
) -> [Biquad<V>; OCTAVE_BANDS] {
    let a = active_bands::<V::Element>(sample_rate);
    let e = |n: i64| V::Element::from_int(n);
    let fs = V::splat(e(sample_rate as i64));
    let fc = octave_centers::<V::Element>();

    // Design points, residual targets in dB.
    let points = 2 * a - 1;
    let mut freq = [V::Element::ZERO; POINTS];
    for k in 0..a {
        freq[2 * k] = fc[k];
        if k + 1 < a {
            freq[2 * k + 1] = <V::Element as FloatElement>::sqrt(fc[k] * fc[k + 1]);
        }
    }
    let mut w = [V::ZERO; POINTS];
    let mut residual = [V::ZERO; POINTS];
    for p in 0..points {
        w[p] = V::TWO * V::PI * V::splat(freq[p]) / fs;
        let want = if p % 2 == 0 {
            target[p / 2]
        } else {
            (target[p / 2] + target[p / 2 + 1]) * V::HALF
        };
        let stage1 = power_db(section_power(lo, w[p]) * section_power(hi, w[p]));
        residual[p] = want - stage1;
    }

    // Bandwidths per aceq.m.
    let mut w0 = [V::ZERO; OCTAVE_BANDS];
    let mut bw = [V::ZERO; OCTAVE_BANDS];
    for k in 0..a {
        w0[k] = V::splat(e(2)) * V::PI * V::splat(fc[k]) / fs;
        bw[k] = w0[k] * const_splat!(ratio <V::Element>: 3 / 2);
    }
    if a == OCTAVE_BANDS {
        let (b8, b9): (V, V) = (
            const_splat!(ratio <V::Element>: 93 / 100),
            const_splat!(ratio <V::Element>: 78 / 100),
        );
        bw[7] *= b8;
        bw[8] *= b9;
        bw[9] = w0[9] * const_splat!(ratio <V::Element>: 76 / 100);
    } else {
        // A top band near Nyquist gets band 10's narrower width: a peak filter is unstable
        // once its bandwidth reaches pi.
        let widest = V::PI * const_splat!(ratio <V::Element>: 9 / 10);
        let narrow = w0[a - 1] * const_splat!(ratio <V::Element>: 76 / 100);
        bw[a - 1] = bw[a - 1].cmp_gt(widest).select(narrow, bw[a - 1]);
    }

    // Interaction matrix at the 19 dB prototype, first solve.
    let proto: V = const_splat!(int <V::Element>: 19);
    let mut b = [[V::ZERO; OCTAVE_BANDS]; POINTS];
    for k in 0..a {
        let f = Biquad::peak(w0[k], bw[k], proto);
        for p in 0..points {
            b[p][k] = f.db(w[p]) / proto;
        }
    }
    let g = least_squares(&b, &residual, a, points);

    // Second solve with each column at its own gain (the prototype where the gain is
    // ~0). Under 1e-3 dB the f32 peak gain rounds to 1, the filter is the identity
    // and its column all zeros, which makes the normal equations singular.
    let tiny: V = const_splat!(ratio <V::Element>: 1 / 1_000);
    let mut b2 = b;
    for k in 0..a {
        let f = Biquad::peak(w0[k], bw[k], g[k]);
        let small = g[k].abs().cmp_lt(tiny);
        for p in 0..points {
            b2[p][k] = small.select(b[p][k], f.db(w[p]) / g[k]);
        }
    }
    let g = least_squares(&b2, &residual, a, points);

    let mut bands = [Biquad::IDENTITY; OCTAVE_BANDS];
    for k in 0..a {
        bands[k] = Biquad::peak(w0[k], bw[k], g[k]);
    }
    bands
}

/// An octave graphic equalizer: gains in dB at the band centres of [`octave_centers`]
/// (bands from [`active_bands`] up are ignored), by the same two-stage design as the
/// loop absorption (module docs): first-order shelves to the outer bands' gains around
/// the median gain, then a peak filter per band for the rest. Per lane, so each lane
/// (channel or voice) can have its own curve.
///
/// One use is a reverb's tone correction, matching its output spectrum to a measured
/// response's (`fit::tone_correction_db`, feature `alloc`).
#[derive(Debug, Clone, Copy)]
pub struct OctaveEq<V: FloatVector> {
    lo: Section<V>,
    hi: Section<V>,
    bands: [Biquad<V>; OCTAVE_BANDS],
    active: usize,
}

#[thermite::no_panic_all]
impl<V: TranscendentalMath> OctaveEq<V> {
    /// The same `gains_db` on every lane.
    ///
    /// # Panics
    ///
    /// If fewer than two bands are active (sample rates under 160 Hz).
    #[inline(always)]
    #[may_panic]
    pub fn new(sample_rate: u32, gains_db: [V::Element; OCTAVE_BANDS]) -> Self {
        let mut g = [V::ZERO; OCTAVE_BANDS];
        for (v, &d) in g.iter_mut().zip(&gains_db) {
            *v = V::splat(d);
        }
        Self::with_lane_gains(sample_rate, g)
    }

    /// Gains per lane: band `k`'s gain for lane `j` is lane `j` of `gains_db[k]`.
    ///
    /// # Panics
    ///
    /// If fewer than two bands are active (sample rates under 160 Hz).
    // RULE ZERO: runs once at construction (a median network and three `exp`s, then
    // the filter design), and the `lin` closure is init-time too. Move into a dispatched
    // helper if it grows.
    #[may_panic]
    pub fn with_lane_gains(sample_rate: u32, gains_db: [V; OCTAVE_BANDS]) -> Self {
        let a = active_bands::<V::Element>(sample_rate);
        assert!(a >= 2, "two or more octave bands below 0.4 fs");
        let fs = V::splat(V::Element::from_int(sample_rate as thermite::LargeInt));
        let fc = octave_centers::<V::Element>();
        // Median per lane (a sorting network of min / max).
        let mut sorted = gains_db;
        for i in 1..a {
            for j in (1..=i).rev() {
                let (x, y) = (sorted[j - 1].min(sorted[j]), sorted[j - 1].max(sorted[j]));
                (sorted[j - 1], sorted[j]) = (x, y);
            }
        }
        let median = if a % 2 == 1 {
            sorted[a / 2]
        } else {
            (sorted[a / 2 - 1] + sorted[a / 2]) * V::HALF
        };
        let per_db: V = const_splat!(ratio <V::Element>: 1 / 20);
        let lin = |db: V| (db * per_db * V::LN_10).exp();
        let xover = [
            <V::Element as FloatElement>::sqrt(fc[0] * fc[1]),
            <V::Element as FloatElement>::sqrt(fc[a - 2] * fc[a - 1]),
        ];
        let (lo, hi) = shelves(fs, [lin(gains_db[0]), lin(median), lin(gains_db[a - 1])], xover);
        let bands = octave_peaks(sample_rate, &gains_db, &lo, &hi);
        Self { lo, hi, bands, active: a }
    }

    /// The response in dB at `frequency` Hz, per lane.
    #[inline(always)]
    #[may_panic]
    pub fn response_db(&self, sample_rate: u32, frequency: V::Element) -> V {
        let fs = V::Element::from_int(sample_rate as thermite::LargeInt);
        let w = V::splat((V::Element::PI + V::Element::PI) * frequency / fs);
        let mut p = section_power(&self.lo, w) * section_power(&self.hi, w);
        for b in &self.bands[..self.active] {
            p *= b.power(w);
        }
        power_db(p)
    }
}

#[thermite::no_panic_all]
impl<V: TranscendentalMath> Node<V> for OctaveEq<V> {
    const LATENCY: usize = 4;
    const FMA_OPS: usize = 6 + 5 * OCTAVE_BANDS;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        let mut y = self.hi.tick::<P>(self.lo.tick::<P>(x));
        // `active` is at most the band count, so the `take` never cuts short.
        for b in self.bands.iter_mut().take(self.active) {
            y = b.tick::<P>(y);
        }
        y
    }

    #[inline(always)]
    fn reset(&mut self) {
        (self.lo.s, self.hi.s) = (V::ZERO, V::ZERO);
        for b in &mut self.bands {
            (b.s1, b.s2) = (V::ZERO, V::ZERO);
        }
    }
}

/// Points of the decay curve [`octave_t30`] integrates over.
pub const CURVE_POINTS: usize = 384;

/// The log-spaced frequencies (Hz) where [`octave_t30`] samples a decay curve: from 16
/// times below the lowest octave's lower edge to Nyquist.
#[inline(always)]
#[thermite::no_panic]
pub fn curve_frequencies<E: FloatElement + ScalarMath>(sample_rate: u32) -> [E; CURVE_POINTS] {
    let lo = octave_centers::<E>()[0] / (E::SQRT_2 * const { E::ConstInt::<16>::VALUE });
    let hi = E::from_int(sample_rate as thermite::LargeInt) * const { E::ConstRatio::<1, 2>::VALUE };
    let step = (hi / lo).scalar_ln() / E::from_int(CURVE_POINTS as thermite::LargeInt - 1);
    let mut f = [E::ZERO; CURVE_POINTS];
    for (i, v) in f.iter_mut().enumerate() {
        *v = lo * (step * E::from_int(i as thermite::LargeInt)).scalar_exp();
    }
    f
}

/// The octave-band T30 (ISO 3382-1: -5...-35 dB fit of the Schroeder curve) that an
/// impulse response with decay times `t60` (seconds, at `freq` from
/// [`curve_frequencies`]) reads through a Butterworth octave filter around band `band`
/// of [`octave_centers`], fourth order per edge (two bilinear second-order sections, as
/// `analysis::band`). The generic, allocation-free form of
/// `analysis::predicted_band_t30` on a fixed grid.
///
/// A band holds a range of decay rates, so its energy decay is a sum of exponentials,
/// with `|H(f)|^2` the band filter's power:
///
/// ```math
/// \mathrm{EDC}(t) \propto \int |H(f)|^2 \, T_{60}(f) \, e^{-t \ln(10^6) / T_{60}(f)} \, d f.
/// ```
///
/// A bilinear Butterworth section at `f_c` has `$|H|^2 = 1 / (1 + (t / t_c)^{\pm 4})$`
/// with `$t = \tan(\pi f / f_s)$`. `None` if the fit finds no decay.
pub fn octave_t30<E: FloatElement + ScalarMath>(
    sample_rate: u32,
    freq: &[E; CURVE_POINTS],
    t60: &[E; CURVE_POINTS],
    band: usize,
) -> Option<E> {
    const LEN: usize = 256;
    let fs = E::from_int(sample_rate as thermite::LargeInt);
    let fc = octave_centers::<E>()[band];
    let tan_at = |f: E| (E::PI * f / fs).scalar_tan();
    let (lo, hi) = (fc / E::SQRT_2, fc * E::SQRT_2);
    let t_lo = tan_at(lo);
    let has_hi = hi + hi < fs;
    let t_hi = if has_hi { tan_at(hi) } else { E::ONE };
    let ln_1e6 = const { E::ConstInt::<6>::VALUE } * E::LN_10;

    // Per point: weight |H|^2 T60 f (df = f d ln f on the log grid) and decay rate.
    let mut weight = [E::ZERO; CURVE_POINTS];
    let mut rate = [E::ZERO; CURVE_POINTS];
    let mut peak = E::ZERO;
    for i in 0..CURVE_POINTS {
        let t = tan_at(freq[i]);
        let r = t_lo / t;
        let r2 = r * r;
        let mut p = E::ONE / (E::ONE + r2 * r2);
        if has_hi {
            let s = t / t_hi;
            let s2 = s * s;
            p = p / (E::ONE + s2 * s2);
        }
        weight[i] = p * p * t60[i] * freq[i];
        rate[i] = ln_1e6 / t60[i];
        if weight[i] > peak {
            peak = weight[i];
        }
    }
    // Only a finite positive weight ever raises the peak.
    if peak == E::ZERO {
        return None;
    }

    // Time span: the slowest decay within 40 dB of the peak weight falls 70 dB.
    let floor = peak * const { E::ConstRatio::<1, 10_000>::VALUE };
    let mut slowest = E::ZERO;
    for i in 0..CURVE_POINTS {
        if weight[i] > floor && (slowest == E::ZERO || rate[i] < slowest) {
            slowest = rate[i];
        }
    }
    let dt = const { E::ConstInt::<7>::VALUE } * E::LN_10 / slowest / E::from_int(LEN as thermite::LargeInt);

    // EDC by per-point geometric decay: one exp per point.
    let negligible = peak * const { E::ConstRatio::<1, 1_000_000_000>::VALUE };
    let mut q = [E::ZERO; CURVE_POINTS];
    for i in 0..CURVE_POINTS {
        q[i] = (-(rate[i] * dt)).scalar_exp();
    }
    let mut edc = [E::ZERO; LEN];
    for e in edc.iter_mut() {
        let mut s = E::ZERO;
        for i in 0..CURVE_POINTS {
            if weight[i] > negligible {
                s = s + weight[i];
                weight[i] = weight[i] * q[i];
            }
        }
        *e = s;
    }
    let ten = const { E::ConstInt::<10>::VALUE };
    let total = edc[0];
    for e in edc.iter_mut() {
        *e = ten * (*e / total).scalar_log10();
    }

    // Least-squares line over -5...-35 dB.
    let first = edc.iter().position(|&d| d <= -const { E::ConstInt::<5>::VALUE })?;
    let last = edc.iter().position(|&d| d <= -const { E::ConstInt::<35>::VALUE })?;
    if last <= first + 1 {
        return None;
    }
    let (mut sx, mut sy, mut sxx, mut sxy) = (E::ZERO, E::ZERO, E::ZERO, E::ZERO);
    for (j, &d) in edc.iter().enumerate().take(last + 1).skip(first) {
        let x = E::from_int(j as thermite::LargeInt) * dt;
        sx = sx + x;
        sy = sy + d;
        sxx = sxx + x * x;
        sxy = sxy + x * d;
    }
    let n = E::from_int((last - first + 1) as thermite::LargeInt);
    let slope = (n * sxy - sx * sy) / (n * sxx - sx * sx);
    (slope < E::ZERO).then(|| -const { E::ConstInt::<60>::VALUE } / slope)
}
