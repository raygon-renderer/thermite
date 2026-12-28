//! Interpolator-based symbol timing recovery.

use core::marker::PhantomData;

use thermite::prelude::*;

use super::pll::loop_gains;
use super::ted::{History, Iq, TimingErrorDetector};

/// A four-point interpolator: the value `mu` in `[0, 1)` of the way from `x[1]` to
/// `x[2]`, from `x[0..4]` (oldest first).
pub trait Interpolator {
    /// The interpolant.
    fn interpolate<V: FloatVector>(x: &[V; 4], mu: V) -> V;

    /// The derivative of the interpolating polynomial in `mu`, per input sample (the
    /// slope the maximum-likelihood detectors need).
    fn slope<V: FloatVector>(x: &[V; 4], mu: V) -> V;
}

/// Cubic Lagrange interpolation through the four points, as a Farrow structure
/// (F. M. Gardner, "Interpolation in digital modems - Part I: Fundamentals", IEEE Trans.
/// Communications 41(3), 1993): with `a, b, c, d = x[0..4]`,
///
/// ```math
/// y = ((c_3\mu + c_2)\mu + c_1)\mu + b, \quad
/// c_1 = -\tfrac{a}{3} - \tfrac{b}{2} + c - \tfrac{d}{6}, \quad
/// c_2 = \tfrac{a}{2} - b + \tfrac{c}{2}, \quad
/// c_3 = \tfrac{d - a}{6} + \tfrac{b - c}{2}.
/// ```
///
/// Exact for cubics. The slope is `$(3c_3\mu + 2c_2)\mu + c_1$`.
#[derive(Debug, Clone, Copy, Default)]
pub struct CubicLagrange;

#[thermite::no_panic_all]
impl CubicLagrange {
    /// The Farrow coefficients `(c1, c2, c3)`.
    #[inline(always)]
    fn coefficients<V: FloatVector>(x: &[V; 4]) -> (V, V, V) {
        let [a, b, c, d] = *x;
        let sixth: V = thermite::const_splat!(ratio <V::Element>: 1 / 6);
        let third: V = thermite::const_splat!(ratio <V::Element>: 1 / 3);
        let c3 = (d - a).mul_adde(sixth, (b - c) * V::HALF);
        let c2 = (a + c).mul_adde(V::HALF, -b);
        let c1 = d.nmul_adde(sixth, b.nmul_adde(V::HALF, a.nmul_adde(third, c)));
        (c1, c2, c3)
    }
}

#[thermite::no_panic_all]
impl Interpolator for CubicLagrange {
    #[inline(always)]
    fn interpolate<V: FloatVector>(x: &[V; 4], mu: V) -> V {
        let (c1, c2, c3) = Self::coefficients(x);
        c3.mul_adde(mu, c2).mul_adde(mu, c1).mul_adde(mu, x[1])
    }

    #[inline(always)]
    fn slope<V: FloatVector>(x: &[V; 4], mu: V) -> V {
        let (c1, c2, c3) = Self::coefficients(x);
        let three = V::TWO + V::ONE;
        (c3 * three).mul_adde(mu, c2 + c2).mul_adde(mu, c1)
    }
}

/// The piecewise-parabolic Farrow interpolator with free parameter `$\alpha = 1/2$` (L.
/// Erup, F. M. Gardner and R. A. Harris, "Interpolation in digital modems - Part II:
/// Implementation and performance", IEEE Trans. Communications 41(6), 1993): with `a, b,
/// c, d = x[0..4]`,
///
/// ```math
/// y = (v_2\mu + v_1)\mu + b, \quad v_2 = \alpha(d - c - b + a), \quad
/// v_1 = -\alpha d + (1 + \alpha) c + (\alpha - 1) b - \alpha a .
/// ```
///
/// Cheaper than cubic (multiplies by `$\alpha$` are halvings), and exact for straight lines,
/// `y = b` at `$\mu = 0$` and `c` at `$\mu = 1$`, weights summing to 1, symmetric about
/// `$\mu = 1/2$`.
#[derive(Debug, Clone, Copy, Default)]
pub struct PiecewiseParabolic;

#[thermite::no_panic_all]
impl Interpolator for PiecewiseParabolic {
    #[inline(always)]
    fn interpolate<V: FloatVector>(x: &[V; 4], mu: V) -> V {
        let [a, b, c, d] = *x;
        let v2 = ((d + a) - (c + b)) * V::HALF;
        // v1 = c - b + (c + b - a - d) / 2
        let v1 = ((c + b) - (a + d)).mul_adde(V::HALF, c - b);
        v2.mul_adde(mu, v1).mul_adde(mu, b)
    }

    #[inline(always)]
    fn slope<V: FloatVector>(x: &[V; 4], mu: V) -> V {
        let [a, b, c, d] = *x;
        // 2 v2 mu + v1, with 2 v2 = (d + a) - (c + b).
        let v1 = ((c + b) - (a + d)).mul_adde(V::HALF, c - b);
        ((d + a) - (c + b)).mul_adde(mu, v1)
    }
}

/// One output slot of a synchronizer tick ([`SymbolSync::tick`]): per lane, whether an
/// interpolant fell in this input interval, whether it is a strobe (symbol) or a
/// midpoint, its value, where it is, and the detector error (zero off strobes). The
/// fields of lanes outside `valid` are unspecified.
#[derive(Debug, Clone, Copy)]
pub struct Interpolant<V: GenericVector> {
    /// Lanes with an interpolant.
    pub valid: V::Mask,
    /// Lanes whose interpolant is a strobe (a subset of `valid`).
    pub strobe: V::Mask,
    /// The interpolant, real part.
    pub re: V,
    /// The interpolant, imaginary part.
    pub im: V,
    /// Its fractional interval: the interpolant is `mu` samples after the basepoint input
    /// sample (for [`SymbolSync`] two ticks back, input index `n - 2` on tick `n`).
    pub mu: V,
    /// The timing error on strobe lanes, zero elsewhere.
    pub error: V,
}

#[thermite::no_panic_all]
impl<V: FloatVector> Interpolant<V> {
    /// An empty slot (no lane valid).
    #[inline(always)]
    fn none(valid: V::Mask) -> Self {
        Self {
            valid,
            strobe: valid,
            re: V::ZERO,
            im: V::ZERO,
            mu: V::ONE,
            error: V::ZERO,
        }
    }
}

/// The controlled oscillator, detector history and loop filter shared by the
/// synchronizers: everything but the interpolation.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TimingLoop<V: GenericVector, D> {
    d: V,
    sps: V,
    half_sps: V,
    ti: V,
    k1: V,
    k2: V,
    integ: V,
    max_dev: V,
    strobe_next: V,
    hist: History<V>,
    d0: V,
    detector: D,
}

#[thermite::no_panic_all]
impl<V: FloatVector, D: TimingErrorDetector<V>> TimingLoop<V, D> {
    /// The first interpolant falls on tick `delay` at `mu = offset` (basepoint index 0).
    #[inline(always)]
    #[may_panic]
    pub(crate) fn new(detector: D, sps: V, offset: V, delay: V, proportional: V, integral: V, max_dev: V) -> Self {
        assert!(
            (max_dev.cmp_ge(V::ZERO) & max_dev.cmp_lt(V::ONE)).all(),
            "max_dev outside [0, 1)"
        );
        assert!(
            (sps * (V::ONE - max_dev)).cmp_ge(V::ONE).all(),
            "need sps (1 - max_dev) >= 1 input samples per symbol"
        );
        assert!(offset.cmp_ge(V::ZERO).all(), "negative offset");
        let d0 = offset + delay;
        Self {
            d: d0,
            sps,
            half_sps: sps * V::HALF,
            ti: sps * V::HALF,
            k1: proportional,
            k2: integral,
            integ: V::ZERO,
            max_dev,
            strobe_next: V::ONE,
            hist: History::zero(),
            d0,
            detector,
        }
    }

    /// Lanes with an interpolant due in the current input interval.
    #[inline(always)]
    pub(crate) fn due(&self) -> V::Mask {
        self.d.cmp_lt(V::ONE)
    }

    /// The fractional interval of the next interpolant (clamped to 1 on lanes not due).
    #[inline(always)]
    pub(crate) fn mu(&self) -> V {
        self.d.min(V::ONE)
    }

    /// Records the interpolant `y` (slope `slope`, per symbol, ignored unless the
    /// detector uses it) at `mu` on lanes `valid`: history, detector, loop filter, and
    /// the oscillator advanced by the (possibly updated) period.
    #[inline(always)]
    #[may_panic]
    pub(crate) fn update(&mut self, valid: V::Mask, mu: V, y: Iq<V>, slope: Iq<V>) -> Interpolant<V> {
        let is_strobe = self.strobe_next.cmp_eq(V::ONE);
        let strobe = valid & is_strobe;
        let mid = valid & !is_strobe;

        let h = &mut self.hist;
        h.prev_mid = (mid.select(h.mid.0, h.prev_mid.0), mid.select(h.mid.1, h.prev_mid.1));
        h.mid = (mid.select(y.0, h.mid.0), mid.select(y.1, h.mid.1));
        h.prev = (strobe.select(h.cur.0, h.prev.0), strobe.select(h.cur.1, h.prev.1));
        h.cur = (strobe.select(y.0, h.cur.0), strobe.select(y.1, h.cur.1));
        if const { D::USES_SLOPE } {
            h.slope = (strobe.select(slope.0, h.slope.0), strobe.select(slope.1, h.slope.1));
        }

        let e = strobe.select(self.detector.error(&self.hist), V::ZERO);
        self.integ = self.k2.mul_adde(e, self.integ);
        let w = (-self.k1.mul_adde(e, self.integ)).max(-self.max_dev).min(self.max_dev);
        self.ti = strobe.select(self.half_sps.mul_adde(w, self.half_sps), self.ti);

        self.d = valid.select(self.d + self.ti, self.d);
        self.strobe_next = valid.select(V::ONE - self.strobe_next, self.strobe_next);
        Interpolant {
            valid,
            strobe,
            re: y.0,
            im: y.1,
            mu,
            error: e,
        }
    }

    /// The end of a tick: the basepoint moves one input sample on.
    #[inline(always)]
    pub(crate) fn advance(&mut self) {
        self.d -= V::ONE;
    }

    #[inline(always)]
    pub(crate) fn rate_correction(&self) -> V {
        (self.ti / self.half_sps) - V::ONE
    }

    #[inline(always)]
    pub(crate) fn reset(&mut self) {
        self.d = self.d0;
        self.ti = self.half_sps;
        self.integ = V::ZERO;
        self.strobe_next = V::ONE;
        self.hist = History::zero();
    }

    /// One tick of the two-slot schedule, interpolating through a [`Window`].
    #[inline(always)]
    #[may_panic]
    pub(crate) fn tick<W: Window<V>>(&mut self, w: &W) -> [Interpolant<V>; 2] {
        let v0 = self.due();
        let mu = self.mu();
        let (y, s) = self.eval(w, mu);
        let first = self.update(v0, mu, y, s);
        let v1 = self.due() & v0;
        let second = if v1.any() {
            let mu = self.mu();
            let (y, s) = self.eval(w, mu);
            self.update(v1, mu, y, s)
        } else {
            Interpolant::none(v1)
        };
        self.advance();
        [first, second]
    }

    #[inline(always)]
    #[may_panic]
    fn eval<W: Window<V>>(&self, w: &W, mu: V) -> (Iq<V>, Iq<V>) {
        if const { D::USES_SLOPE } {
            let (y, s) = w.eval::<true>(mu);
            (y, (s.0 * self.sps, s.1 * self.sps))
        } else {
            w.eval::<false>(mu)
        }
    }
}

/// The input history of a synchronizer, as seen by [`TimingLoop::tick`]: the
/// interpolant at `mu` and, when `SLOPE`, its slope per input sample (zero otherwise).
pub(crate) trait Window<V> {
    fn eval<const SLOPE: bool>(&self, mu: V) -> (Iq<V>, Iq<V>);
}

/// The four-sample window of [`SymbolSync`].
#[derive(Debug, Clone, Copy)]
struct Four<V, I> {
    re: [V; 4],
    im: [V; 4],
    interp: PhantomData<I>,
}

impl<V: FloatVector, I: Interpolator> Window<V> for Four<V, I> {
    #[inline(always)]
    fn eval<const SLOPE: bool>(&self, mu: V) -> (Iq<V>, Iq<V>) {
        let y = (I::interpolate(&self.re, mu), I::interpolate(&self.im, mu));
        if const { SLOPE } {
            (y, (I::slope(&self.re, mu), I::slope(&self.im, mu)))
        } else {
            (y, (V::ZERO, V::ZERO))
        }
    }
}

/// Symbol timing recovery by interpolation, per lane (F. M. Gardner, "Interpolation in
/// digital modems - Part I: Fundamentals", IEEE Trans. Communications 41(3), 1993): the
/// input stays at its own sample rate, and a controlled oscillator decides where the
/// interpolants fall, two per symbol (strobe and midpoint), and an [`Interpolator`]
/// computes them from the four input samples around each.
///
/// The oscillator is kept as `d`, the distance in input samples from the basepoint to
/// the next interpolant. Each input sample `d` drops by 1. When `d < 1` the interpolant
/// is due at fractional interval `$\mu = d$` (Gardner's `$\mu_k = \eta / W$`, without the
/// division), and `d` grows by the interpolant period `$T_i = (N/2)(1 + w)$`, `N` the
/// nominal input samples per symbol. At every strobe the detector `D` gives an error
/// `e` and a proportional-plus-integral filter sets the period correction
///
/// ```math
/// I_k = I_{k-1} + K_2 e_k, \qquad w_k = -(K_1 e_k + I_k),
/// ```
///
/// so the next strobe comes `$w_k$` symbols early or late: the loop of
/// [`loop_gains`](super::loop_gains) with `$K_0 = 1$` per symbol, updated once per
/// symbol. The integrator absorbs a clock-rate offset (`$w \to$` the offset), so a
/// constant rate error leaves no steady timing error. `w` is clamped to `max_dev`.
///
/// Lanes are independent channels with their own timing: each tick takes one input
/// sample per lane and yields zero, one or two interpolants per lane, in two output
/// slots ([`Interpolant`] masks which lanes each holds, and the second only ever holds a
/// lane whose first does). Two interpolants fall in one input interval when `$T_i < 1$`,
/// which is the classic Gardner loop at exactly two samples per symbol with a receiver
/// clock slower than the transmitter's (the modulo-1 counter of M. Rice, "Digital
/// Communications: A Discrete-Time Approach", Pearson 2009, ch. 8, underflowing twice
/// in one sample). Three would need `$T_i < 1/2$`, so the constructor asks for
/// `$N(1 - \text{max\_dev}) \ge 1$`.
///
/// Detectors that use the slope ([`TimingErrorDetector::USES_SLOPE`], the
/// maximum-likelihood ones) get the derivative of the interpolating polynomial at the
/// strobe, scaled to per symbol by `N`. That derivative is only as good as the
/// interpolator: a cubic through four samples is fine at eight samples per symbol and
/// coarse at two, where a derivative matched filter does better (the polynomial
/// matched-filter synchronizer of this module).
///
/// A self-noise caveat for the slope detectors: their self noise correlates with the
/// loop's own corrections, which moves the lock point late by an amount proportional to
/// the loop bandwidth (see [`MaximumLikelihoodDd`](super::ted::MaximumLikelihoodDd)).
#[derive(Debug, Clone, Copy)]
pub struct SymbolSync<V: GenericVector, D, I> {
    window: Four<V, I>,
    core: TimingLoop<V, D>,
}

#[thermite::no_panic_all]
impl<V: FloatVector, D: TimingErrorDetector<V>, I: Interpolator> SymbolSync<V, D, I> {
    /// A loop with detector `detector` for `sps` input samples per symbol (nominal, per
    /// lane), with the first interpolant, a strobe, `offset` samples after the first
    /// input sample (`offset >= 0`), loop gains `$K_1$`, `$K_2$` (see
    /// [`with_bandwidth`](Self::with_bandwidth)) and period correction clamped to
    /// `max_dev` (a fraction of a symbol in `[0, 1)`, at most `1 - 1 / sps`). The
    /// interpolator is the type parameter `I`.
    ///
    /// # Panics
    ///
    /// If some lane has `max_dev` outside `[0, 1)`, `sps (1 - max_dev) < 1` (an
    /// interpolant period below half an input sample) or a negative `offset`.
    #[inline(always)]
    #[may_panic]
    pub fn new(detector: D, sps: V, offset: V, proportional: V, integral: V, max_dev: V) -> Self {
        Self {
            window: Four {
                re: [V::ZERO; 4],
                im: [V::ZERO; 4],
                interp: PhantomData,
            },
            // The first interpolant is checked on tick 2 (basepoint index 0).
            core: TimingLoop::new(detector, sps, offset, V::TWO, proportional, integral, max_dev),
        }
    }

    /// [`new`](Self::new) with gains from [`loop_gains`](super::loop_gains) for noise
    /// bandwidth `bn_t` (times the symbol period), damping `zeta` and detector gain `kd`.
    #[inline(always)]
    #[may_panic]
    pub fn with_bandwidth(detector: D, sps: V, offset: V, bn_t: V::Element, zeta: V::Element, kd: V::Element, max_dev: V) -> Self {
        let one = <V::Element as thermite::element::Element>::ONE;
        let g = loop_gains(bn_t, zeta, kd, one);
        Self::new(detector, sps, offset, V::splat(g.proportional), V::splat(g.integral), max_dev)
    }

    /// The current period correction `w` (the fractional clock offset the loop has
    /// absorbed, in steady state).
    #[inline(always)]
    pub fn rate_correction(&self) -> V {
        self.core.rate_correction()
    }

    /// One input sample per lane, `re + j im`. Returns this tick's interpolants in time
    /// order: the first slot holds every lane with at least one, the second the lanes
    /// with two (only possible when `$T_i < 1$`). An interpolant's `mu` counts from the
    /// input sample two ticks back.
    #[inline(always)]
    #[may_panic]
    pub fn tick(&mut self, re: V, im: V) -> [Interpolant<V>; 2] {
        let w = &mut self.window;
        w.re = [w.re[1], w.re[2], w.re[3], re];
        w.im = [w.im[1], w.im[2], w.im[3], im];
        self.core.tick(&self.window)
    }

    /// Back to the initial timing, with the history, integrator and period cleared.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.window.re = [V::ZERO; 4];
        self.window.im = [V::ZERO; 4];
        self.core.reset();
    }
}
