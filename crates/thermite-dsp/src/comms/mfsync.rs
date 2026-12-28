//! Symbol timing recovery through a continuously variable matched filter: the
//! interpolator and the matched filter in one, with an exact derivative matched filter
//! for the maximum-likelihood detectors.

use alloc::vec;
use alloc::vec::Vec;

use thermite::math::ScalarMath;
use thermite::prelude::*;

use super::pll::loop_gains;
use super::pulse::root_raised_cosine;
use super::sync::{Interpolant, TimingLoop, Window};
use super::ted::{Iq, TimingErrorDetector};

/// A piecewise-polynomial (Farrow) filter bank: a continuous-time impulse response
/// `h(u)` (`u` in input samples) approximated on each unit interval of `u` by a
/// polynomial of degree `M` in the fractional interval `$\mu$`, so the filter can be
/// evaluated at any phase:
///
/// ```math
/// y(n - D + \mu) = \sum_{m=0}^{M} \mu^m v_m, \qquad
/// v_m = \sum_{k=0}^{L-1} c_m[k]\, x[n-k], \qquad
/// \sum_m c_m[k] \mu^m \approx h(k - D + \mu),
/// ```
///
/// with `L` taps and delay `D = L/2` (C. W. Farrow, "A continuously variable digital
/// delay element", Proc. IEEE ISCAS 1988; used as a matched filter with arbitrary
/// response by J. Vesma and T. Saramaki, "Interpolation filters with arbitrary frequency
/// response for all-digital receivers", Proc. IEEE ISCAS 1996). It is the limit of the
/// polyphase matched-filter bank of f. harris and M. Rice ("Multirate digital filters
/// for symbol timing synchronization in software defined radios", IEEE J. Selected Areas
/// in Communications 19(12), 2001) as the number of phases grows, and the derivative
/// `$dy/d\mu = \sum_m m \mu^{m-1} v_m$` is their derivative matched filter, exact for the
/// polynomial model and free (the `$v_m$` are shared). Every lane may sit at its own
/// phase: only the final polynomial in `$\mu$` is per lane.
///
/// The polynomials interpolate `h` at the `M + 1` Chebyshev points of each interval,
/// so the fit error is at most `$2 \max|h^{(M+1)}| / (4^{M+1} (M+1)!)$` per interval.
#[derive(Debug, Clone)]
pub struct FarrowBank<E> {
    taps: usize,
    degree: usize,
    /// `c[m * taps + k]`.
    coef: Vec<E>,
}

#[thermite::no_panic_all]
impl<E: FloatElement + ScalarMath> FarrowBank<E> {
    /// The bank for the response `h` (a function of `u` in input samples), `taps` taps
    /// (even) and degree `degree`: interval `k` covers `$u \in [k - L/2, k - L/2 + 1)$`.
    ///
    /// # Panics
    ///
    /// If `taps` is zero or odd.
    #[may_panic]
    pub fn from_response<F: Fn(E) -> E>(h: F, taps: usize, degree: usize) -> Self {
        assert!(taps > 0 && taps.is_multiple_of(2), "taps must be even and positive");
        let n = degree + 1;
        // Chebyshev points on [0, 1]: (1 - cos(pi (2i + 1) / (2n))) / 2.
        let nodes: Vec<E> = (0..n)
            .map(|i| {
                let c = (E::from_int((2 * i + 1) as thermite::LargeInt) / E::from_int((2 * n) as thermite::LargeInt)).scalar_cos_pi();
                (E::ONE - c) * E::FRAC_1_2
            })
            .collect();
        // Monomial coefficients of each Lagrange basis polynomial.
        let mut basis = vec![E::ZERO; n * n];
        for i in 0..n {
            let b = &mut basis[i * n..(i + 1) * n];
            b[0] = E::ONE;
            let mut deg = 0;
            let mut den = E::ONE;
            for j in 0..n {
                if j == i {
                    continue;
                }
                // b *= (mu - x_j)
                deg += 1;
                let mut k = deg;
                while k > 0 {
                    b[k] = b[k - 1] - nodes[j] * b[k];
                    k -= 1;
                }
                b[0] = -nodes[j] * b[0];
                den = den * (nodes[i] - nodes[j]);
            }
            for c in b.iter_mut() {
                *c = *c / den;
            }
        }
        let half = E::from_int((taps / 2) as thermite::LargeInt);
        let mut coef = vec![E::ZERO; n * taps];
        for k in 0..taps {
            let u0 = E::from_int(k as thermite::LargeInt) - half;
            for i in 0..n {
                let v = h(u0 + nodes[i]);
                for m in 0..n {
                    coef[m * taps + k] = coef[m * taps + k] + v * basis[i * n + m];
                }
            }
        }
        Self { taps, degree, coef }
    }

    /// The root-raised-cosine matched filter of roll-off `beta` for `sps` input samples
    /// per symbol, over `span` symbols (`span * sps` taps, rounded up to even), scaled by
    /// the sample period `1 / sps` so that root-raised-cosine symbols at unit amplitude
    /// come out as raised-cosine symbols at unit amplitude (the continuous convolution,
    /// exact for sampling above the pulse bandwidth `(1 + beta) / 2`).
    #[may_panic]
    pub fn root_raised_cosine(beta: E, sps: E, span: usize, degree: usize) -> Self {
        let mut taps = 0usize;
        let span_e = E::from_int(span as thermite::LargeInt);
        while E::from_int(taps as thermite::LargeInt) < span_e * sps {
            taps += 1;
        }
        taps += taps % 2;
        let inv = E::ONE / sps;
        Self::from_response(|u| root_raised_cosine(u * inv, beta) * inv, taps, degree)
    }
}

#[thermite::no_panic_all]
impl<E: Copy> FarrowBank<E> {
    /// The number of taps `L`.
    pub fn taps(&self) -> usize {
        self.taps
    }

    /// The polynomial degree `M`.
    pub fn degree(&self) -> usize {
        self.degree
    }

    /// The coefficient `$c_m[k]$`.
    #[may_panic]
    pub fn coefficient(&self, m: usize, k: usize) -> E {
        self.coef[m * self.taps + k]
    }
}

/// The sample history and splatted bank of a [`MatchedSync`].
#[derive(Debug, Clone)]
struct Bank<V> {
    /// Per degree, the taps oldest-sample first (`c_m[L - 1 - j]`), splatted.
    rev: Vec<V>,
    taps: usize,
    degree: usize,
    /// Doubled ring buffers: the last `L` samples are `buf[w..w + L]`.
    re: Vec<V>,
    im: Vec<V>,
    w: usize,
}

#[thermite::no_panic_all]
impl<V: FloatVector> Bank<V> {
    #[inline(always)]
    fn push(&mut self, re: V, im: V) {
        let l = self.taps;
        let w = self.w;
        // The rings hold `2L` with `w < L`.
        for (ring, v) in [(&mut self.re, re), (&mut self.im, im)] {
            if let Some(x) = ring.get_mut(w) {
                *x = v;
            }
            if let Some(x) = ring.get_mut(w + l) {
                *x = v;
            }
        }
        self.w = if w + 1 == l { 0 } else { w + 1 };
    }

    /// `v_m` for both arms.
    #[inline(always)]
    fn branch(&self, m: usize) -> Iq<V> {
        let l = self.taps;
        // `m <= degree` rows of `rev`, and the rings hold `2L` with `w < L`.
        let c = self.rev.get(m * l..(m + 1) * l).unwrap_or_default();
        let xr = self.re.get(self.w..self.w + l).unwrap_or_default();
        let xi = self.im.get(self.w..self.w + l).unwrap_or_default();
        let (mut r0, mut r1, mut i0, mut i1) = (V::ZERO, V::ZERO, V::ZERO, V::ZERO);
        let (cc, ct) = c.as_chunks::<2>();
        let (rc, rt) = xr.as_chunks::<2>();
        let (ic, it) = xi.as_chunks::<2>();
        for ((c, r), i) in cc.iter().zip(rc).zip(ic) {
            r0 = c[0].mul_adde(r[0], r0);
            r1 = c[1].mul_adde(r[1], r1);
            i0 = c[0].mul_adde(i[0], i0);
            i1 = c[1].mul_adde(i[1], i1);
        }
        for ((c, r), i) in ct.iter().zip(rt).zip(it) {
            r0 = c.mul_adde(*r, r0);
            i0 = c.mul_adde(*i, i0);
        }
        (r0 + r1, i0 + i1)
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> Window<V> for Bank<V> {
    #[inline(always)]
    fn eval<const SLOPE: bool>(&self, mu: V) -> (Iq<V>, Iq<V>) {
        let top = self.branch(self.degree);
        let (mut y, mut s) = (top, (V::ZERO, V::ZERO));
        let mut m = self.degree;
        while m > 0 {
            m -= 1;
            if const { SLOPE } {
                // d/dmu of the Horner value so far: s = s mu + y.
                s = (s.0.mul_adde(mu, y.0), s.1.mul_adde(mu, y.1));
            }
            let v = self.branch(m);
            y = (y.0.mul_adde(mu, v.0), y.1.mul_adde(mu, v.1));
        }
        (y, s)
    }
}

/// Symbol timing recovery with the matched filter as the interpolator, per lane: the
/// loop of [`SymbolSync`](super::SymbolSync) (two interpolants per symbol, zero to two
/// per input sample, the same detectors and gains), with each interpolant computed by a
/// [`FarrowBank`] directly from the unfiltered input, and the slope for the
/// maximum-likelihood detectors from the same bank's derivative (f. harris and M. Rice,
/// "Multirate digital filters for symbol timing synchronization in software defined
/// radios", IEEE J. Selected Areas in Communications 19(12), 2001: matched filter and
/// derivative matched filter at the timing phase, here at a continuous phase). Works at
/// two samples per symbol, where a four-point interpolator's derivative is too coarse.
///
/// Feed it the received samples before matched filtering. An interpolant's `mu` counts
/// from the input sample `L/2` ticks back (index `n - L/2` on tick `n`).
#[derive(Debug, Clone)]
pub struct MatchedSync<V: GenericVector, D> {
    bank: Bank<V>,
    core: TimingLoop<V, D>,
}

#[thermite::no_panic_all]
impl<V: FloatVector, D: TimingErrorDetector<V>> MatchedSync<V, D> {
    /// A loop through `bank` for `sps` input samples per symbol (the rate the bank was
    /// designed for), the first interpolant (a strobe) `offset` samples after input
    /// sample 0, loop gains `$K_1$`, `$K_2$` and period correction clamped to `max_dev`.
    ///
    /// # Panics
    ///
    /// As [`SymbolSync::new`](super::SymbolSync::new).
    // RULE ZERO: construction only; splats the bank into a Vec once. Move into a
    // dispatched helper if it grows vector arithmetic.
    #[may_panic]
    pub fn new(bank: &FarrowBank<V::Element>, detector: D, sps: V, offset: V, proportional: V, integral: V, max_dev: V) -> Self {
        let l = bank.taps;
        let n = bank.degree + 1;
        let mut rev = Vec::with_capacity(n * l);
        for m in 0..n {
            for j in 0..l {
                rev.push(V::splat(bank.coef[m * l + (l - 1 - j)]));
            }
        }
        let delay = V::splat(V::Element::from_int((l / 2) as thermite::LargeInt));
        Self {
            bank: Bank {
                rev,
                taps: l,
                degree: bank.degree,
                re: vec![V::ZERO; 2 * l],
                im: vec![V::ZERO; 2 * l],
                w: 0,
            },
            core: TimingLoop::new(detector, sps, offset, delay, proportional, integral, max_dev),
        }
    }

    /// [`new`](Self::new) with gains from [`loop_gains`](super::loop_gains) for noise
    /// bandwidth `bn_t` (times the symbol period), damping `zeta` and detector gain `kd`.
    #[allow(clippy::too_many_arguments)]
    // RULE ZERO: construction only; two splats, then `new`.
    #[may_panic]
    pub fn with_bandwidth(bank: &FarrowBank<V::Element>, detector: D, sps: V, offset: V, bn_t: V::Element, zeta: V::Element, kd: V::Element, max_dev: V) -> Self {
        let one = <V::Element as thermite::element::Element>::ONE;
        let g = loop_gains(bn_t, zeta, kd, one);
        Self::new(bank, detector, sps, offset, V::splat(g.proportional), V::splat(g.integral), max_dev)
    }

    /// The current period correction `w`.
    #[inline(always)]
    pub fn rate_correction(&self) -> V {
        self.core.rate_correction()
    }

    /// One unfiltered input sample per lane, `re + j im`. Returns the interpolants (matched
    /// filter outputs) of this tick, as [`SymbolSync::tick`](super::SymbolSync::tick).
    #[inline(always)]
    #[may_panic]
    pub fn tick(&mut self, re: V, im: V) -> [Interpolant<V>; 2] {
        self.bank.push(re, im);
        self.core.tick(&self.bank)
    }

    /// Back to the initial timing, with the history, integrator and period cleared.
    #[inline(always)]
    pub fn reset(&mut self) {
        for x in self.bank.re.iter_mut().chain(self.bank.im.iter_mut()) {
            *x = V::ZERO;
        }
        self.bank.w = 0;
        self.core.reset();
    }
}
