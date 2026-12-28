//! Damped spring easing.

use thermite::into_vector::promote_value;
use thermite::math::policy::Policy;
use thermite::math::scalar::Unwrap;
use thermite::math::{FloatConsts, PrimalProjection, RealMathWithPolicy, TranscendentalMathWithPolicy};
use thermite::prelude::*;

use super::{Easing, fold, unfold};
use crate::CurveVector;

/// The unit step response of a damped spring with damping ratio `$\zeta$` and
/// natural frequency `$\omega$` (radians per unit of `t`), released from rest:
///
/// ```math
/// x(t) = 1 - e^{-\zeta\omega t}\left(C(t) + \zeta\omega\, S(t)\right)
/// ```
///
/// with `$C = \cos(w t)$`, `$S = \sin(w t) / w$`, `$w = \omega\sqrt{1 - \zeta^2}$` when
/// underdamped (`$\zeta < 1$`, it overshoots and rings), `C = 1`, `S = t` when
/// critically damped, and `cosh` / `sinh` with `$w = \omega\sqrt{\zeta^2 - 1}$`
/// when overdamped. Each lane takes its own regime. The overdamped form is
/// evaluated as two decaying exponentials, so it cannot overflow.
///
/// A spring never arrives: `x(1)` is 1 only to within the residual
/// oscillation, so choose `$\omega$` and `$\zeta$` that settle by `t = 1`.
///
/// Near `t = 0`, where the closed forms subtract two values near 1 (the
/// response starts as `$\omega^2 t^2 / 2$`), it is evaluated from its Taylor
/// series instead, `$t^2 \sum_k x_{k+2} t^k$`, whose coefficients follow from the
/// equation of motion `$x'' + 2 \zeta\omega x' + \omega^2 x = \omega^2$`. That
/// holds in every regime and keeps the start relatively accurate. The series
/// is used while `$\omega (1 + 2 \zeta) |t| \le 1$`, where 18 terms reach f64
/// precision.
///
/// | Variant | Form |
/// |---|---|
/// | out | `x(t)` |
/// | in | `1 - x(1 - t)` |
/// | in-out | the in curve at `2m`, halved, folded about `$1/2$` |
/// | out-in | `$x(2m) / 2$` folded about `$1/2$` |
#[derive(Clone, Copy, Debug, Unwrap)]
pub struct Spring<V> {
    /// `$\zeta\omega$`.
    decay: V,
    /// Damped frequency over `$\pi$` (under), or `$\omega\sqrt{\zeta^2 - 1}$` (over).
    w: V,
    /// `$1 - \zeta^2$`: its sign picks the regime.
    q: V,
    /// Taylor coefficients of `x` from `$t^2$` up, for small `t`.
    series: [V; SERIES],
    /// The series is used while `|t|` is at most this.
    t_series: V,
}

/// Terms of the small-`t` series: about `2 / 19!` relative to the leading term at the edge of its window.
const SERIES: usize = 18;

#[thermite::no_panic_all]
impl<V: TranscendentalMathWithPolicy + FloatConsts> Spring<V> {
    /// Damping ratio `$\zeta \ge 0$` and natural frequency `$\omega > 0$`.
    #[inline(always)]
    pub fn new(zeta: V, omega: V) -> Self {
        let q = V::ONE - zeta * zeta;
        let r = q.abs().sqrt() * omega;
        let under = q.cmp_gt(V::ZERO);

        // y = 1 - x solves y'' + 2 zeta omega y' + omega^2 y = 0, y(0) = 1, y'(0) = 0:
        // (n + 2)(n + 1) y_(n+2) = -(2 zeta omega (n + 1) y_(n+1) + omega^2 y_n).
        let (two_zw, w2) = ((zeta + zeta) * omega, omega * omega);
        let (mut y0, mut y1) = (V::ONE, V::ZERO);
        let mut series = [V::ZERO; SERIES];
        let mut n = 0;
        while n < SERIES {
            let n1 = V::splat(V::Element::from_int(n as thermite::LargeInt + 1));
            let n2 = V::splat(V::Element::from_int(n as thermite::LargeInt + 2));
            let y2 = -(two_zw * n1).mul_adde(y1, w2 * y0) / (n2 * n1);
            series[n] = -y2;
            (y0, y1) = (y1, y2);
            n += 1;
        }

        Self {
            decay: zeta * omega,
            w: under.select(r * V::FRAC_1_PI, r),
            q,
            series,
            t_series: V::ONE / (omega * (V::ONE + zeta + zeta)),
        }
    }

    /// SwiftUI's `(duration, bounce)` parameterization: `$\omega = 2\pi / \mathrm{duration}$`
    /// (duration in units of `t`), `$\zeta = 1 - \mathrm{bounce}$` for `bounce >= 0` and
    /// `$1 / (1 + \mathrm{bounce})$` below, with `bounce` in `(-1, 1)`.
    #[inline(always)]
    pub fn from_duration_bounce(duration: V, bounce: V) -> Self {
        let omega = V::TAU / duration;
        let over = V::ONE / (V::ONE + bounce);
        let zeta = bounce.cmp_ge(V::ZERO).select(V::ONE - bounce, over);
        Self::new(zeta, omega)
    }
}

#[thermite::no_panic_all]
impl<S: Copy> Spring<S> {
    #[inline(always)]
    fn x<P: Policy, V: TranscendentalMathWithPolicy + FloatConsts + PrimalProjection>(&self, t: V) -> V
    where
        S: IntoVector<V::Primal>,
    {
        let (decay, w, q, t_series) = (
            promote_value::<V>(self.decay),
            promote_value::<V>(self.w),
            promote_value::<V>(self.q),
            promote_value::<V>(self.t_series),
        );
        // Each closed form is written around expm1 so it does not subtract from 1.
        // What cancellation remains is first order in t, and the series covers small t.
        let a = decay;
        let at = a * t;
        let em1 = (-at).exp_m1_p::<P>();
        // Under, u = pi w t: 1 - e^{-at} (cos u + b sin u), b = a / (pi w). With the
        // half angle (s, c) = sincos(u / 2): cos u = 1 - 2s^2, sin u = 2sc, so
        // x = -expm1(-at) + 2 e^{-at} s (s - b c).
        let (s, c) = (w * t * V::HALF).sincos_pi_p::<P>();
        let b = a * V::FRAC_1_PI / w;
        let under = ((em1 + V::ONE) * (s + s)).mul_adde(b.nmul_adde(c, s), -em1);
        // Critical: 1 - e^{-at} (1 + at) = -expm1(-at) - at e^{-at}.
        let critical = -at.mul_adde(em1 + V::ONE, em1);
        // Over: 1 - [(1 + k) e^{-(a - r) t} + (1 - k) e^{-(a + r) t}] / 2, k = a / r,
        // = -[(1 + k) expm1(-(a - r) t) + (1 - k) expm1(-(a + r) t)] / 2: decaying
        // exponentials only, so nothing overflows.
        let r = w;
        let (ep, em) = ((-((a - r) * t)).exp_m1_p::<P>(), (-((a + r) * t)).exp_m1_p::<P>());
        let k = a / r;
        let over = -((V::ONE + k) * ep + (V::ONE - k) * em) * V::HALF;
        let regime = q.cmp_lt(V::ZERO).select(over, critical);
        let closed = q.cmp_gt(V::ZERO).select(under, regime);

        let mut acc = promote_value::<V>(self.series[SERIES - 1]);
        let mut k = SERIES - 1;
        while k > 0 {
            k -= 1;
            acc = acc.mul_adde(t, promote_value::<V>(self.series[k]));
        }
        let series = (t * t) * acc;
        t.abs().cmp_le(t_series).select(series, closed)
    }
}

#[thermite::no_panic_all]
impl<E: FloatElement, S: Copy> Easing<E, S> for Spring<S> {
    #[inline(always)]
    fn ease_in_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        S: IntoVector<T::Primal>,
    {
        T::ONE - self.x::<P, T>(T::ONE - t)
    }

    #[inline(always)]
    fn ease_out_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        S: IntoVector<T::Primal>,
    {
        self.x::<P, T>(t)
    }

    #[inline(always)]
    fn ease_in_out_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        S: IntoVector<T::Primal>,
    {
        let (lo, m) = fold(t);
        unfold(lo, (T::ONE - self.x::<P, T>(T::ONE - (m + m))) * T::HALF)
    }

    #[inline(always)]
    fn ease_out_in_p<P: Policy, T>(self, t: T) -> T
    where
        T: RealMathWithPolicy + FloatConsts + PrimalProjection<Primal: CurveVector<Element = E>>,
        S: IntoVector<T::Primal>,
    {
        let (lo, m) = fold(t);
        unfold(lo, self.x::<P, T>(m + m) * T::HALF)
    }
}
