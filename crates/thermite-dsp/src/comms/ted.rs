//! Timing-error detectors for [`SymbolSync`](super::SymbolSync), and their gains for
//! raised-cosine pulses.
//!
//! Each detector sees the last four interpolants of a two-per-symbol stream, ending at
//! the strobe (symbol) sample `y_k`, and the slope at the strobe: [`History`]. Samples
//! are complex `(re, im)`, and real signals (BPSK, PAM) put zero in `im`. The sign
//! convention is shared: the error is positive when the strobes are late (sampling
//! after the symbol centre), so the loop subtracts it. The expected error over random symbols as a function of the timing
//! offset `$\tau$` (in symbols) is the S-curve. Its slope at 0 is the detector gain
//! `$K_d$` that [`loop_gains`](super::loop_gains) needs. For independent equiprobable
//! `$\pm1$` symbols on each arm and an end-to-end pulse `g` with `g(0) = 1` (each arm
//! adds the same amount, so QPSK with `$\pm1 \pm j$` symbols doubles these):
//!
//! | detector | S-curve | `$K_d$`, raised cosine |
//! |---|---|---|
//! | [`Gardner`] | `$\sum_q g(\tau + q - \frac12)[g(\tau + q) - g(\tau + q - 1)]$` | [`gardner_gain`] |
//! | [`ZeroCrossing`] | `$g(\tau - \frac12) - g(\tau + \frac12)$` | [`zero_crossing_gain`] |
//! | [`EarlyLate`] | `$g(\tau - \frac12) - g(\tau + \frac12)$` | [`zero_crossing_gain`] |
//! | [`MuellerMuller`] | `$\frac12[g(\tau - 1) - g(\tau + 1)]$` | [`mueller_muller_gain`] |
//! | [`MaximumLikelihood`] | `$-\sum_q g(\tau + q) g'(\tau + q)$` | [`ml_gain`] |
//! | [`MaximumLikelihoodDd`] | `$-g'(\tau)$` | [`ml_dd_gain`] |
//!
//! The decision-aided detectors slice each arm to `-1`, `0` or `+1`. For other
//! constellations scale the symbols to unit arms first (or scale `$K_d$`).

use thermite::math::ScalarMath;
use thermite::prelude::*;

use super::pulse::raised_cosine_derivative;

/// One complex sample, `(re, im)`.
pub type Iq<V> = (V, V);

/// The last four interpolants at a strobe, oldest first: `$y_{k-3/2}$`, `$y_{k-1}$`,
/// `$y_{k-1/2}$`, `$y_k$` (strobes at whole indices, midpoints between).
#[derive(Debug, Clone, Copy)]
pub struct History<V> {
    /// `$y_{k-3/2}$`, the midpoint before the previous strobe.
    pub prev_mid: Iq<V>,
    /// `$y_{k-1}$`, the previous strobe.
    pub prev: Iq<V>,
    /// `$y_{k-1/2}$`, the midpoint.
    pub mid: Iq<V>,
    /// `$y_k$`, the strobe.
    pub cur: Iq<V>,
    /// `$y'_k$`, the time derivative at the strobe per symbol, filled in only for
    /// detectors with [`TimingErrorDetector::USES_SLOPE`] (zero otherwise).
    pub slope: Iq<V>,
}

#[thermite::no_panic_all]
impl<V: FloatVector> History<V> {
    /// All zero.
    #[inline(always)]
    pub fn zero() -> Self {
        let z = (V::ZERO, V::ZERO);
        Self {
            prev_mid: z,
            prev: z,
            mid: z,
            cur: z,
            slope: z,
        }
    }
}

/// A timing-error detector: the error at a strobe from the interpolant history.
pub trait TimingErrorDetector<V> {
    /// Whether [`error`](Self::error) reads [`History::slope`] (the synchronizer then
    /// computes it).
    const USES_SLOPE: bool = false;

    /// The error (positive when the strobes are late).
    fn error(&self, h: &History<V>) -> V;
}

/// The hard decision on one arm: `+1`, `-1`, or `0` for an exact zero.
#[inline(always)]
#[thermite::no_panic]
pub fn slice<V: FloatVector>(x: V) -> V {
    x.cmp_gt(V::ZERO).select(V::ONE, x.cmp_lt(V::ZERO).select(-V::ONE, V::ZERO))
}

/// `$\mathrm{Re}\{a\, b^*\}$`.
#[inline(always)]
#[thermite::no_panic]
fn re_mul_conj<V: FloatVector>(a: Iq<V>, b: Iq<V>) -> V {
    a.0.mul_adde(b.0, a.1 * b.1)
}

/// Gardner's detector (F. M. Gardner, "A BPSK/QPSK timing-error detector for sampled
/// receivers", IEEE Trans. Communications 34(5), 1986, eq. 11 on both arms):
/// `$e = \mathrm{Re}\{y_{k-1/2}\,(y_k - y_{k-1})^*\}$`. Non-data-aided and independent of the
/// carrier phase, at two samples per symbol. Its S-curve is
/// `$(4/T) G_R \sin(2\pi\tau/T)$` (Appendix A) with `$G_R = \int_0^{1/T} G(f) G(1/T - f)
/// \sin(\pi f T) df$`: only the excess band contributes, so the gain falls with the
/// roll-off and self noise grows (intended for 40-100% excess bandwidth).
#[derive(Debug, Clone, Copy, Default)]
pub struct Gardner;

#[thermite::no_panic_all]
impl<V: FloatVector> TimingErrorDetector<V> for Gardner {
    #[inline(always)]
    fn error(&self, h: &History<V>) -> V {
        re_mul_conj(h.mid, (h.cur.0 - h.prev.0, h.cur.1 - h.prev.1))
    }
}

/// The zero-crossing detector, Gardner's with the strobes replaced by their decisions:
/// `$e = \mathrm{Re}\{y_{k-1/2}\,(\hat a_k - \hat a_{k-1})^*\}$`. Decision directed, no
/// self noise from the strobe samples, but the midpoint still carries intersymbol
/// interference below full roll-off.
#[derive(Debug, Clone, Copy, Default)]
pub struct ZeroCrossing;

#[thermite::no_panic_all]
impl<V: FloatVector> TimingErrorDetector<V> for ZeroCrossing {
    #[inline(always)]
    fn error(&self, h: &History<V>) -> V {
        let da = (slice(h.cur.0) - slice(h.prev.0), slice(h.cur.1) - slice(h.prev.1));
        re_mul_conj(h.mid, da)
    }
}

/// The early-late detector at two samples per symbol: the decision on a strobe times
/// the difference of the samples half a symbol before and after it,
/// `$e = \mathrm{Re}\{\hat a_{k-1}^*\,(y_{k-3/2} - y_{k-1/2})\}$`. Evaluated one symbol late
/// (the late sample of strobe `k` is not in yet when `k` arrives), which adds a symbol
/// of loop delay: keep the loop bandwidth small.
#[derive(Debug, Clone, Copy, Default)]
pub struct EarlyLate;

#[thermite::no_panic_all]
impl<V: FloatVector> TimingErrorDetector<V> for EarlyLate {
    #[inline(always)]
    fn error(&self, h: &History<V>) -> V {
        let a = (slice(h.prev.0), slice(h.prev.1));
        re_mul_conj((h.prev_mid.0 - h.mid.0, h.prev_mid.1 - h.mid.1), a)
    }
}

/// The Mueller and Muller detector (K. H. Mueller and M. Muller, "Timing recovery in
/// digital synchronous data receivers", IEEE Trans. Communications 24(5), 1976, eq. 49),
/// one sample per symbol (the midpoints are unused):
/// `$e = \frac12 \mathrm{Re}\{y_{k-1} \hat a_k^* - y_k \hat a_{k-1}^*\}$`, the negative of
/// the paper's `$z_k$` so that late is positive. Its S-curve is the paper's type A timing
/// function `$\frac12[h(\tau - 1) - h(\tau + 1)]$`, zero at the centre of an even pulse.
/// Needs carrier lock. With Nyquist pulses it has no self noise at the lock point.
#[derive(Debug, Clone, Copy, Default)]
pub struct MuellerMuller;

#[thermite::no_panic_all]
impl<V: FloatVector> TimingErrorDetector<V> for MuellerMuller {
    #[inline(always)]
    fn error(&self, h: &History<V>) -> V {
        let a = (slice(h.cur.0), slice(h.cur.1));
        let b = (slice(h.prev.0), slice(h.prev.1));
        (re_mul_conj(h.prev, a) - re_mul_conj(h.cur, b)) * V::HALF
    }
}

/// The non-data-aided maximum-likelihood detector (U. Mengali and A. N. D'Andrea,
/// "Synchronization Techniques for Digital Receivers", Plenum 1997, sec. 7.3; the
/// derivative-matched-filter detector of f. harris and M. Rice, "Multirate digital
/// filters for symbol timing synchronization in software defined radios", IEEE J.
/// Selected Areas in Communications 19(12), 2001):
/// `$e = -\mathrm{Re}\{y_k\, y'^*_k\}$`, `y'` the time derivative of the matched-filter
/// output at the strobe ([`History::slope`]), one sample per symbol. It climbs the
/// strobe energy `$|y|^2$`, whose peak is the symbol centre. Its S-curve is
/// `$-\sum_q g(\tau + q) g'(\tau + q) = 2\pi R(1)\sin(2\pi\tau)$` by Poisson summation,
/// `$R(1) = \int G(f) G(1 - f) df$`, and for a raised cosine `$R(1) = \beta/8$`:
/// `$\frac{\pi\beta}{4}\sin(2\pi\tau)$`, gain [`ml_gain`]. Self noise and gain both come
/// from the excess band only, as for [`Gardner`].
#[derive(Debug, Clone, Copy, Default)]
pub struct MaximumLikelihood;

#[thermite::no_panic_all]
impl<V: FloatVector> TimingErrorDetector<V> for MaximumLikelihood {
    const USES_SLOPE: bool = true;

    #[inline(always)]
    fn error(&self, h: &History<V>) -> V {
        -re_mul_conj(h.cur, h.slope)
    }
}

/// The decision-directed maximum-likelihood detector (U. Mengali and A. N. D'Andrea,
/// "Synchronization Techniques for Digital Receivers", Plenum 1997, sec. 7.4):
/// `$e = -\mathrm{Re}\{\hat a^*_k\, y'_k\}$`, the derivative of the matched-filter output
/// weighted by the decision. With correct decisions its S-curve is `$-g'(\tau)$` and its
/// gain `$-g''(0)$` ([`ml_dd_gain`]). Its noise is white (the decisions decorrelate
/// successive errors) with variance `$\frac{N_0}{2}(-g''(0))$` per arm for a
/// root-raised-cosine matched filter, so a loop of noise bandwidth `$B_n$` reaches the
/// modified Cramer-Rao bound `$\mathrm{var}\,\tau \approx B_n T N_0 / (4\pi^2 \int f^2 G(f)\, df)$`.
/// Self noise at lock comes from the slope of the neighbours, `$-a_k \sum_{q \ne 0}
/// a_{k-q} g'(q)$` (the same for [`MaximumLikelihood`], since `$y_k = a_k$` there), with
/// spectrum `$\sum_{q \ne 0} g'(q)^2 (1 - \cos q\omega)$` per symbol: zero at DC (an odd
/// `g'` makes successive terms cancel), so it reaches a narrow loop only through the
/// loop's high-pass skirt, and grows with the loop bandwidth.
///
/// It also biases the lock point. The loop's correction `$\tau_k = \sum_{m \ge 1} r_m
/// v_{k-m}$` (`r` the loop's response to detector noise `v`) carries `$a_k a_{k-m}$`
/// terms, which the next-order term `$-\tau\, a_k \sum_{q \ne 0} a_{k-q} g''(q)$` of the
/// error turns into a mean: to first order in the loop gains
///
/// ```math
/// K_d\, \bar\tau = \sum_{m \ge 1} r_m\, g'(m)\, g''(m)
/// ```
///
/// (for [`MaximumLikelihood`] add `$-2 g'(m) \sum_{r \ne 0, -m} g'(r) g'(m + r)$` per
/// term, from its `$-\tau s_k^2$` term). Both are proportional to the loop bandwidth. For
/// a raised cosine of roll-off 0.5 the strobes sit late by roughly a third of `$B_nT$`
/// symbols (DD) and about one `$B_nT$` (NDA). [`MuellerMuller`] has neither effect.
#[derive(Debug, Clone, Copy, Default)]
pub struct MaximumLikelihoodDd;

#[thermite::no_panic_all]
impl<V: FloatVector> TimingErrorDetector<V> for MaximumLikelihoodDd {
    const USES_SLOPE: bool = true;

    #[inline(always)]
    fn error(&self, h: &History<V>) -> V {
        let a = (slice(h.cur.0), slice(h.cur.1));
        -re_mul_conj(h.slope, a)
    }
}

/// [`MaximumLikelihood`]'s gain for a raised-cosine pulse of roll-off `beta`: `$K_d =
/// 4\pi^2 R(1) = \pi^2\beta/2$` (unit symbols on one arm). On the roll-off band, `$f =
/// 1/2 + x$`, `$G(f)G(1 - f) = \frac14\cos^2(\pi x/\beta)$`, whose integral over
/// `$|x| \le \beta/2$` is `$\beta/8$`. Equivalently `$-g''(0) - \sum_q g'(q)^2$`.
#[thermite::no_panic]
pub fn ml_gain<E: FloatElement + ScalarMath>(beta: E) -> E {
    E::PI * E::PI * beta * E::FRAC_1_2
}

/// [`MaximumLikelihoodDd`]'s gain for a raised-cosine pulse: `$K_d = -g''(0) =
/// \pi^2/3 + \beta^2(\pi^2 - 8)$` (unit symbols on one arm), from the Taylor series
/// `$g(t) = 1 + t^2(4\beta^2 - \pi^2/6 - \pi^2\beta^2/2) + O(t^4)$` of the product of
/// `$\operatorname{sinc} t$`, `$\cos \pi\beta t$` and `$1/(1 - 4\beta^2 t^2)$`.
#[thermite::no_panic]
pub fn ml_dd_gain<E: FloatElement + ScalarMath>(beta: E) -> E {
    let pi2 = E::PI * E::PI;
    pi2 / E::from_int(3) + beta * beta * (pi2 - E::from_int(8))
}

/// [`Gardner`]'s gain for a raised-cosine pulse of roll-off `beta` in `[0, 1]` (unit
/// symbols on one arm, `g(0) = 1`): `$K_d = 8\pi G_R = 8\sin(\pi\beta/2) / (4 - \beta^2)$`
/// per symbol of timing error. In closed form because on the roll-off band, with `$f =
/// 1/2 + x$`, `$G(f)G(1 - f) = \frac14\cos^2(\pi x/\beta)$` and `$\sin \pi f = \cos \pi x$`,
/// so `$G_R = \frac14\int_{-\beta/2}^{\beta/2} \cos^2(\pi x/\beta)\cos(\pi x)\,dx =
/// \sin(\pi\beta/2) / (\pi(4 - \beta^2))$`.
#[thermite::no_panic]
pub fn gardner_gain<E: FloatElement + ScalarMath>(beta: E) -> E {
    E::from_int(8) * (beta * E::FRAC_1_2).scalar_sin_pi() / (E::from_int(4) - beta * beta)
}

/// [`ZeroCrossing`]'s (and [`EarlyLate`]'s) gain for a raised-cosine pulse: `$K_d =
/// -2 g'(1/2)$` (unit symbols on one arm).
#[thermite::no_panic]
pub fn zero_crossing_gain<E: FloatElement + ScalarMath>(beta: E) -> E {
    -(E::ONE + E::ONE) * raised_cosine_derivative(E::FRAC_1_2, beta)
}

/// [`MuellerMuller`]'s gain for a raised-cosine pulse: `$K_d = -g'(1)$`, the slope `s(0)`
/// of Mueller and Muller's Table I (unit symbols on one arm).
#[thermite::no_panic]
pub fn mueller_muller_gain<E: FloatElement + ScalarMath>(beta: E) -> E {
    -raised_cosine_derivative(E::ONE, beta)
}
