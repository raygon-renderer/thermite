//! Pulse shaping: raised-cosine and root-raised-cosine Nyquist pulses, the Gaussian
//! pulse of GMSK, and matched filters.
//!
//! Time is in symbols (`T = 1`). The pointwise functions evaluate the pulses without
//! cancellation at their removable singularities, so the taps are accurate at and near
//! `t = 0`, `|t| = 1/(2 beta)` (raised cosine) and `|t| = 1/(4 beta)` (root raised
//! cosine). The derivations are on each function. Taps cover `span` symbols at `sps`
//! samples per symbol, centred, `span * sps + 1` of them. Run them with any FIR:
//! [`filter::Fir`](crate::filter::Fir) per sample, [`filter::LaneFir`](crate::filter::LaneFir)
//! with per-lane taps, or [`conv::DirectFir`](crate::conv::DirectFir) over blocks.

use alloc::vec::Vec;

use thermite::math::ScalarMath;
use thermite::prelude::*;

/// `$\operatorname{sinc} x = \sin(\pi x) / (\pi x)$`, 1 at 0.
#[inline(always)]
#[thermite::no_panic]
fn sinc<E: FloatElement + ScalarMath>(x: E) -> E {
    if x == E::ZERO { E::ONE } else { x.scalar_sin_pi() / (E::PI * x) }
}

/// `$\operatorname{sinc}'(x) = (\cos \pi x - \operatorname{sinc} x) / x$`, and for `|x| < 1/4`
/// the Taylor series `$\sum_{n \ge 1} (-1)^n 2n\, \pi^{2n} x^{2n-1} / (2n+1)!$` (14 terms, the
/// next below `$10^{-18}$` relative), which avoids the cancellation.
#[thermite::no_panic]
fn sinc_derivative<E: FloatElement + ScalarMath>(x: E) -> E {
    let quarter = E::ONE / E::from_int(4);
    let ax = if x < E::ZERO { -x } else { x };
    if ax >= quarter {
        return ((x).scalar_cos_pi() - sinc(x)) / x;
    }
    let y = E::PI * E::PI * x * x;
    // Coefficients c_n = (-1)^n 2n / (2n+1)!, Horner in y from the top.
    const TERMS: usize = 14;
    let mut c = [E::ZERO; TERMS];
    let mut fact = E::from_int(6); // (2n+1)! at n = 1
    let mut n = 1;
    while n <= TERMS {
        let sign = if n % 2 == 1 { -E::ONE } else { E::ONE };
        c[n - 1] = sign * E::from_int(2 * n as thermite::LargeInt) / fact;
        fact = fact * E::from_int(((2 * n + 2) * (2 * n + 3)) as thermite::LargeInt);
        n += 1;
    }
    let mut acc = E::ZERO;
    let mut k = TERMS;
    while k > 0 {
        k -= 1;
        acc = acc * y + c[k];
    }
    E::PI * E::PI * x * acc
}

/// The raised-cosine pulse with roll-off `beta` in `[0, 1]`, unit symbol period:
///
/// ```math
/// g(t) = \operatorname{sinc}(t)\, \frac{\cos(\pi\beta t)}{1 - (2\beta t)^2},
/// ```
///
/// a Nyquist pulse (`g(0) = 1`, `g(k) = 0` at every other integer `k`, exactly here).
/// The quotient is `0/0` at `$|t| = 1/(2\beta)$`. With `$v = 2\beta|t| - 1$`,
/// `$\cos(\pi\beta t) = \cos(\pi(1+v)/2) = -\sin(\pi v / 2)$` and `$1 - (1+v)^2 = -v(2+v)$`,
/// so the factor is `$\frac{\pi}{2}\operatorname{sinc}(v/2) / (2 + v)$`: no cancellation, and
/// at the singular point it gives the limit `$\frac{\pi}{4}\operatorname{sinc}(1/(2\beta))$`.
/// That form is used for `$2\beta|t| > 1/2$`, the plain one below.
#[thermite::no_panic]
pub fn raised_cosine<E: FloatElement + ScalarMath>(t: E, beta: E) -> E {
    let at = if t < E::ZERO { -t } else { t };
    let w = (beta + beta) * at;
    let half = E::FRAC_1_2;
    let c = if w <= half {
        (beta * at).scalar_cos_pi() / ((E::ONE - w) * (E::ONE + w))
    } else {
        let v = w - E::ONE;
        half * E::PI * sinc(v * half) / (E::ONE + E::ONE + v)
    };
    sinc(t) * c
}

/// The derivative `g'(t)` of [`raised_cosine`], by the product rule on its two
/// factors in the same two forms (the second, `$\frac{\pi}{2}\operatorname{sinc}(v/2)/(2+v)$`,
/// differentiated in `v`, `$dv/dt = 2\beta$`), with the derivative of sinc from its Taylor
/// series near 0. Odd in `t`. The gains of the decision-aided timing detectors are
/// values of it ([`ted`](super::ted)).
#[thermite::no_panic]
pub fn raised_cosine_derivative<E: FloatElement + ScalarMath>(t: E, beta: E) -> E {
    let neg = t < E::ZERO;
    let at = if neg { -t } else { t };
    let two = E::ONE + E::ONE;
    let w = two * beta * at;
    let half = E::FRAC_1_2;
    let (c, dc) = if w <= half {
        let den = (E::ONE - w) * (E::ONE + w);
        let cs = (beta * at).scalar_cos_pi();
        let sn = (beta * at).scalar_sin_pi();
        let c = cs / den;
        let dc = -(E::PI * beta * sn) / den + cs * E::from_int(4) * beta * w / (den * den);
        (c, dc)
    } else {
        let v = w - E::ONE;
        let s = two + v;
        let c = half * E::PI * sinc(v * half) / s;
        let dcdv = half * E::PI * (half * sinc_derivative(v * half) / s - sinc(v * half) / (s * s));
        (c, two * beta * dcdv)
    };
    let d = sinc_derivative(at) * c + sinc(at) * dc;
    if neg { -d } else { d }
}

/// The root-raised-cosine pulse with roll-off `beta` in `[0, 1]`, unit symbol period,
/// whose self-convolution is [`raised_cosine`] (`$\int h^2\,dt = 1$`):
///
/// ```math
/// h(t) = \frac{\sin(\pi t(1-\beta)) + 4\beta t \cos(\pi t(1+\beta))}{\pi t\,(1 - (4\beta t)^2)} .
/// ```
///
/// Two removable singularities. At `t = 0`, dividing through by `$\pi t$` gives
/// `$h = [(1-\beta)\operatorname{sinc}((1-\beta)t) + \frac{4\beta}{\pi}\cos(\pi t(1+\beta))] /
/// (1 - u^2)$` with `$u = 4\beta|t|$`, value `$1 - \beta + 4\beta/\pi$`. At `$u = 1$` both
/// numerator and denominator vanish. Writing `$v = u - 1$`, `$a = \pi / (4\beta)$`:
/// `$\pi t(1 \pm \beta) = (1+v)(a \pm \pi/4)$` and `$\sin((1+v)(a - \pi/4)) =
/// -\cos(C - v\pi/2)$` with `$C = \pi t(1+\beta)$`, so
/// `$u\cos C + \sin(\pi t(1-\beta)) = v \cos C - 2\sin(C - v\pi/4)\sin(v\pi/4)$`. Dividing by
/// `$v$` (`$\sin(v\pi/4)/v = \frac{\pi}{4}\operatorname{sinc}(v/4)$`, `$C - v\pi/4 = \pi t +
/// \pi/4$`) and by `$1 - u^2 = -v(2+v)$`:
///
/// ```math
/// h(t) = -\frac{4\beta}{\pi}\,
/// \frac{\cos(\pi t(1+\beta)) - \frac{\pi}{2}\sin(\pi t + \frac{\pi}{4})\operatorname{sinc}(v/4)}{u\,(2+v)},
/// ```
///
/// cancellation-free near `u = 1`, used for `$|u - 1| < 1/2$`. At `v = 0` it reduces to
/// the textbook limit `$\frac{\beta}{\sqrt2}[(1 + \frac{2}{\pi})\sin a + (1 - \frac{2}{\pi})\cos a]$`.
#[thermite::no_panic]
pub fn root_raised_cosine<E: FloatElement + ScalarMath>(t: E, beta: E) -> E {
    let at = if t < E::ZERO { -t } else { t };
    let four = E::from_int(4);
    let u = four * beta * at;
    let v = u - E::ONE;
    let half = E::FRAC_1_2;
    let av = if v < E::ZERO { -v } else { v };
    if av < half {
        let quarter = E::ONE / four;
        let num = (at * (E::ONE + beta)).scalar_cos_pi() - half * E::PI * (at + quarter).scalar_sin_pi() * sinc(v * quarter);
        -(four * beta / E::PI) * num / (u * (E::ONE + E::ONE + v))
    } else {
        let one_m = E::ONE - beta;
        let num = one_m * sinc(one_m * at) + four * beta / E::PI * (at * (E::ONE + beta)).scalar_cos_pi();
        num / ((E::ONE - u) * (E::ONE + u))
    }
}

/// `n - len / 2` over `sps`: the time of tap `n` of `len + 1` centred taps, exact for
/// integer and half-integer offsets.
#[inline(always)]
#[thermite::no_panic]
fn tap_time<E: FloatElement>(n: usize, len: usize, sps: usize) -> E {
    let num = 2 * n as thermite::LargeInt - len as thermite::LargeInt;
    E::from_int(num) / E::from_int(2 * sps as thermite::LargeInt)
}

#[inline(always)]
fn check_shape<E: FloatElement>(beta: E, sps: usize, span: usize) {
    assert!(beta >= E::ZERO && beta <= E::ONE, "roll-off outside [0, 1]");
    assert!(sps >= 1 && span >= 1, "need samples and symbols");
}

/// Raised-cosine taps, `span * sps + 1` of them, centred on the peak (`$g(0) = 1$`).
/// The taps at whole symbols from the centre are exactly zero.
///
/// # Panics
///
/// If `beta` is outside `[0, 1]` or `sps` or `span` is zero.
pub fn raised_cosine_taps<E: FloatElement + ScalarMath>(beta: E, sps: usize, span: usize) -> Vec<E> {
    check_shape(beta, sps, span);
    let len = span * sps;
    (0..=len).map(|n| raised_cosine(tap_time::<E>(n, len, sps), beta)).collect()
}

/// Root-raised-cosine taps, `span * sps + 1` of them, centred, scaled to unit energy
/// (`$\sum h_n^2 = 1$`), so that the cascade of two (transmit and matched filter) has
/// unit gain at the strobe: their convolution is the raised cosine with peak 1, up to
/// the truncation of the tails.
///
/// # Panics
///
/// If `beta` is outside `[0, 1]` or `sps` or `span` is zero.
pub fn root_raised_cosine_taps<E: FloatElement + ScalarMath>(beta: E, sps: usize, span: usize) -> Vec<E> {
    check_shape(beta, sps, span);
    let len = span * sps;
    let mut h: Vec<E> = (0..=len).map(|n| root_raised_cosine(tap_time::<E>(n, len, sps), beta)).collect();
    let mut e = E::ZERO;
    for &x in &h {
        e = e + x * x;
    }
    let s = E::ONE / e.scalar_sqrt();
    for x in &mut h {
        *x = *x * s;
    }
    h
}

/// `$\sigma = \sqrt{\ln 2} / (2\pi\, BT)$`, the standard deviation (in symbols) of the
/// Gaussian filter with 3 dB bandwidth `BT`.
#[inline(always)]
#[thermite::no_panic]
fn gaussian_sigma<E: FloatElement + ScalarMath>(bt: E) -> E {
    E::LN_2.scalar_sqrt() / ((E::PI + E::PI) * bt)
}

/// Taps of the Gaussian lowpass of GMSK with bandwidth-time product `bt` (3 dB
/// bandwidth `B` times the symbol period): `$h(t) = e^{-t^2 / (2\sigma^2)}$`,
/// `$\sigma = \sqrt{\ln 2}/(2\pi\, BT)$`, whose spectrum `$e^{-(\ln 2 / 2)(f/B)^2}$` is
/// `$1/\sqrt2$` at `B` (K. Murota and K. Hirade, "GMSK modulation for digital mobile radio
/// telephony", IEEE Trans. Communications 29(7), 1981). `span * sps + 1` taps, centred,
/// scaled to unit sum (unit gain at DC).
///
/// # Panics
///
/// If `bt` is not positive or `sps` or `span` is zero.
pub fn gaussian_taps<E: FloatElement + ScalarMath>(bt: E, sps: usize, span: usize) -> Vec<E> {
    assert!(bt > E::ZERO, "bandwidth-time product must be positive");
    assert!(sps >= 1 && span >= 1, "need samples and symbols");
    let sigma = gaussian_sigma(bt);
    let k = E::ONE / ((E::ONE + E::ONE) * sigma * sigma);
    let len = span * sps;
    let mut h: Vec<E> = (0..=len)
        .map(|n| {
            let t = tap_time::<E>(n, len, sps);
            (-(t * t * k)).scalar_exp()
        })
        .collect();
    let mut s = E::ZERO;
    for &x in &h {
        s = s + x;
    }
    for x in &mut h {
        *x = *x / s;
    }
    h
}

/// `$\int_a^b f$` by Romberg extrapolation of the trapezoid rule, to a relative
/// tolerance of a few ulps of `scale` (or `2^{16}` intervals). For smooth integrands.
fn romberg<E: FloatElement, F: Fn(E) -> E>(f: F, a: E, b: E, scale: E) -> E {
    const LEVELS: usize = 17;
    let mut r = [E::ZERO; LEVELS];
    let half = E::FRAC_1_2;
    let mut h = b - a;
    r[0] = half * h * (f(a) + f(b));
    let mut points = 1usize;
    let tol = E::EPSILON * E::from_int(8) * scale;
    let mut i = 1;
    while i < LEVELS {
        // Trapezoid on 2^i intervals: halve h and add the new midpoints.
        h = h * half;
        let mut sum = E::ZERO;
        let mut k = 0;
        while k < points {
            sum = sum + f(a + h * E::from_int((2 * k + 1) as thermite::LargeInt));
            k += 1;
        }
        points *= 2;
        let mut prev = r[0];
        r[0] = half * r[0] + h * sum;
        // Richardson: r[j] = r[j-1] + (r[j-1] - prev[j-1]) / (4^j - 1).
        let mut pow4 = E::ONE;
        let mut j = 1;
        while j <= i {
            pow4 = pow4 * E::from_int(4);
            let next = r[j - 1] + (r[j - 1] - prev) / (pow4 - E::ONE);
            prev = r[j];
            r[j] = next;
            j += 1;
        }
        let diff = r[i] - r[i - 1];
        let ad = if diff < E::ZERO { -diff } else { diff };
        if i >= 4 && ad <= tol {
            return r[i];
        }
        i += 1;
    }
    r[LEVELS - 1]
}

/// The GMSK frequency pulse: a unit-length (one symbol) rectangle through the Gaussian
/// filter of bandwidth-time product `bt`,
///
/// ```math
/// g(t) = \frac12 \int_{t - 1/2}^{t + 1/2} \frac{e^{-\tau^2/(2\sigma^2)}}{\sigma\sqrt{2\pi}}\, d\tau
///      = \frac12 \left[ Q\!\left(\frac{t - 1/2}{\sigma}\right) - Q\!\left(\frac{t + 1/2}{\sigma}\right) \right],
/// ```
///
/// `$\sigma = \sqrt{\ln 2}/(2\pi\, BT)$` (Murota and Hirade 1981), normalized so that
/// `$\int g\, dt = 1/2$`: the phase of MSK (modulation index 1/2) moves `$\pi\int g = \pi/2$`
/// per symbol. Its shifts sum to a constant, `$\sum_k g(t - k) = 1/2$` for every `t`.
/// Evaluated by Romberg integration of the Gaussian. `span * sps + 1` samples, centred.
///
/// # Panics
///
/// If `bt` is not positive or `sps` or `span` is zero.
pub fn gmsk_frequency_pulse<E: FloatElement + ScalarMath>(bt: E, sps: usize, span: usize) -> Vec<E> {
    assert!(bt > E::ZERO, "bandwidth-time product must be positive");
    assert!(sps >= 1 && span >= 1, "need samples and symbols");
    let sigma = gaussian_sigma(bt);
    let k = E::ONE / ((E::ONE + E::ONE) * sigma * sigma);
    let norm = E::ONE / (sigma * (E::PI + E::PI).scalar_sqrt());
    let half = E::FRAC_1_2;
    let len = span * sps;
    (0..=len)
        .map(|n| {
            let t = tap_time::<E>(n, len, sps);
            let f = |x: E| (-(x * x * k)).scalar_exp() * norm;
            half * romberg(f, t - half, t + half, E::ONE)
        })
        .collect()
}

/// The matched filter of real `taps`: the time reverse, `$h_{mf}[n] = h[N - 1 - n]$`
/// (the conjugate is the identity for real taps). For the symmetric pulses here it
/// equals the taps.
pub fn matched_filter<E: Copy>(taps: &[E]) -> Vec<E> {
    taps.iter().rev().copied().collect()
}
