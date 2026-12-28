//! The window method: the ideal response's impulse response, truncated and tapered.
//! The counterparts of `scipy.signal`'s `firwin`, `firwin2`, `kaiserord`, `kaiser_beta`
//! and `kaiser_atten`. The Kaiser formulas are from J. F. Kaiser, "Nonrecursive digital filter
//! design using the I0-sinh window function" (Proc. IEEE ISCAS, 1974) as given in
//! Oppenheim and Schafer, "Discrete-Time Signal Processing", 7.5.3.

use thermite::const_splat;
use thermite::math::ScalarMath;
use thermite::math::TranscendentalMathWithPolicy;
use thermite::math::policy::DefaultPolicy;
use thermite::prelude::*;

use super::Symmetry;
use crate::window::{Window, window_p};

/// The taper of a window-method design.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DesignWindow<V> {
    /// One of the fixed shapes.
    Shape(Window),
    /// The Kaiser window with shape parameter `beta` (per lane), see [`kaiser_beta`].
    Kaiser(V),
}

/// `$I_0(x)$`, the modified Bessel function of order zero, by its power series
/// `$\sum_k (x^2 / 4)^k / (k!)^2$`. Every term is positive, so the sum is accurate to a few
/// ulps. It overflows above `x` of about 700 (`f64`) or 90 (`f32`). The term count grows
/// like `x`, so this is for design-time arguments (Kaiser windows), not hot loops.
#[inline(always)]
#[thermite::no_panic]
pub fn bessel_i0<V: FloatVector>(x: V) -> V {
    let q = x * x * const_splat!(ratio <V::Element>: 1 / 4);
    let eps = V::splat(<V::Element as FloatConsts>::EPSILON);
    let (mut sum, mut term) = (V::ONE, V::ONE);
    let mut k = V::ONE;
    for _ in 0..2000 {
        term = term * q / (k * k);
        sum += term;
        if !term.cmp_gt(sum * eps).any() {
            break;
        }
        k += V::ONE;
    }
    sum
}

/// The Kaiser window with shape `beta` at position `t` in 0...1 across it:
/// `$I_0(\beta \sqrt{1 - (2t - 1)^2}) / I_0(\beta)$`.
#[inline(always)]
#[thermite::no_panic]
pub fn kaiser<V: FloatVector>(beta: V, t: V) -> V {
    // 1 - (2t - 1)^2 = 4 t (1 - t), exact at the ends.
    let r = (t * (V::ONE - t)).max(V::ZERO).sqrt();
    bessel_i0(beta * (r + r)) / bessel_i0(beta)
}

/// The Kaiser `beta` for a stopband `attenuation` in dB (a positive number): `0.1102 (A -
/// 8.7)` above 50 dB, `0.5842 (A - 21)^0.4 + 0.07886 (A - 21)` from 21 to 50 dB, and 0
/// (rectangular) below.
#[thermite::no_panic]
pub fn kaiser_beta<E: FloatElement + ScalarMath>(attenuation: E) -> E {
    let a = attenuation;
    if a > E::from_int(50) {
        E::from_ratio(1102, 10000) * (a - E::from_ratio(87, 10))
    } else if a > E::from_int(21) {
        let d = a - E::from_int(21);
        E::from_ratio(5842, 10000) * d.scalar_powf(E::from_ratio(2, 5)) + E::from_ratio(7886, 100000) * d
    } else {
        E::ZERO
    }
}

/// The stopband attenuation in dB of a Kaiser-window design with `taps` taps and
/// transition `width` (Hz): `$2.285 (N - 1) \pi \Delta + 7.95$`, `$\Delta$` the width as a
/// fraction of the Nyquist rate.
#[thermite::no_panic]
pub fn kaiser_atten<E: FloatElement + ScalarMath>(taps: usize, width: E, sample_rate: E) -> E {
    let nyq_width = (width + width) / sample_rate;
    E::from_ratio(2285, 1000) * sint::<E>(taps.saturating_sub(1)) * E::PI * nyq_width + E::from_ratio(795, 100)
}

/// The length and Kaiser `beta` of a window-method design with at most `ripple` dB of
/// error (the stopband attenuation, and the passband ripple is the same in linear terms) and
/// transition `width` (Hz): the smallest `N` with [`kaiser_atten`]`(N, width) >= ripple`,
/// and [`kaiser_beta`]`(ripple)`. The formula can miss the attenuation by a fraction of a
/// dB in the first sidelobe. An even `N` puts a zero at the Nyquist frequency. Add one
/// for a highpass or bandstop.
///
/// # Panics
///
/// If `ripple` is below 8 dB (outside the formula's range) or `width` is not positive.
pub fn kaiserord<E: FloatElement + ScalarMath>(ripple: E, width: E, sample_rate: E) -> (usize, E) {
    let a = if ripple < E::ZERO { -ripple } else { ripple };
    assert!(a >= E::from_int(8), "ripple too small for the Kaiser formula");
    assert!(width > E::ZERO, "width must be positive");
    let nyq_width = (width + width) / sample_rate;
    let x = (a - E::from_ratio(795, 100)) / (E::from_ratio(2285, 1000) * E::PI * nyq_width) + E::ONE;
    let mut n = 1;
    while sint::<E>(n) < x {
        n += 1;
    }
    (n, kaiser_beta(a))
}

/// A window-method design into `taps` (`N` taps per lane): the ideal response that passes
/// alternate bands between the `cutoffs` (Hz, increasing, strictly between 0 and the
/// Nyquist rate), starting with a passband at DC if `pass_zero` (lowpass, bandstop, ...)
/// and a stopband otherwise (highpass, bandpass, ...), truncated to `N` taps around the
/// centre and tapered by `window` (its symmetric form). With `scale`, the taps are scaled
/// to unit gain at the centre of the first passband (DC, the Nyquist frequency, or the
/// middle of the band). As `scipy.signal.firwin`.
///
/// # Panics
///
/// If `taps` or `cutoffs` is empty, or `N` is even and the band at the Nyquist frequency
/// passes (an even-length symmetric filter is zero there).
#[thermite::dispatch(V, outline)]
pub fn firwin<V: TranscendentalMathWithPolicy>(
    taps: &mut [V],
    cutoffs: &[V],
    pass_zero: bool,
    window: DesignWindow<V>,
    scale: bool,
    sample_rate: V,
) {
    let n = taps.len();
    assert!(n > 0 && !cutoffs.is_empty(), "need taps and cutoffs");
    let pass_nyquist = cutoffs.len().is_multiple_of(2) == pass_zero;
    assert!(!(pass_nyquist && n.is_multiple_of(2)), "an even-length filter cannot pass the Nyquist frequency");
    let to_nyq = V::TWO / sample_rate;
    // Passband edges in Nyquist units, as (left, right) pairs.
    let edge = |i: usize| -> V {
        if pass_zero {
            if i == 0 { V::ZERO } else { cutoffs.get(i - 1).map_or(V::ONE, |&c| c * to_nyq) }
        } else {
            cutoffs.get(i).map_or(V::ONE, |&c| c * to_nyq)
        }
    };
    let edges = cutoffs.len() + usize::from(pass_zero) + usize::from(pass_nyquist);
    let alpha = half_int::<V>(n - 1);
    for (i, h) in taps.iter_mut().enumerate() {
        let m = int::<V>(i) - alpha;
        let mut acc = V::ZERO;
        let mut b = 0;
        while b < edges {
            let (left, right) = (edge(b), edge(b + 1));
            acc += right * (right * m).sinc_pi() - left * (left * m).sinc_pi();
            b += 2;
        }
        *h = acc * taper(window, i, n);
    }
    mirror(taps, false);
    if scale {
        let (left, right) = (edge(0), edge(1));
        let f = if pass_zero {
            V::ZERO
        } else if edges == 2 && pass_nyquist {
            V::ONE
        } else {
            (left + right) * V::HALF
        };
        let mut s = V::ZERO;
        for (i, h) in taps.iter().enumerate() {
            s = h.mul_adde((f * (int::<V>(i) - alpha)).cos_pi(), s);
        }
        let inv = V::ONE / s;
        for h in taps.iter_mut() {
            *h *= inv;
        }
    }
}

/// A frequency-sampling design into `taps` (`N` taps per lane): the gain interpolated
/// linearly through the points (`freq`, `gain`) on `nfreqs` evenly spaced frequencies
/// from DC to the Nyquist rate (default `1 + 2^ceil(log2 N)`), inverted with the
/// linear-phase shift, truncated to `N` taps and tapered by `window` (`None`: no taper).
/// `freq` runs from 0 to `sample_rate / 2` (Hz), nondecreasing. A frequency given twice
/// is a jump in gain (sampled at the jump as the mean of the two sides). As
/// `scipy.signal.firwin2`, with [`Symmetry::Odd`] for `antisymmetric=True`.
///
/// # Panics
///
/// If `freq` and `gain` differ in length, `freq` does not start at 0 and end at the
/// Nyquist rate, `nfreqs <= N`, or the gain is not zero where the type forces a zero
/// (type II at the Nyquist rate, type III at both ends, type IV at DC).
#[thermite::dispatch(V, outline)]
pub fn firwin2<V: TranscendentalMathWithPolicy>(
    taps: &mut [V],
    freq: &[V],
    gain: &[V],
    symmetry: Symmetry,
    window: Option<DesignWindow<V>>,
    nfreqs: Option<usize>,
    sample_rate: V,
) {
    let n = taps.len();
    let points = freq.len();
    assert!(n > 0 && points >= 2 && gain.len() == points, "freq and gain must match");
    let nyq = sample_rate * V::HALF;
    assert!(
        freq[0].cmp_eq(V::ZERO).all() && freq[points - 1].cmp_eq(nyq).all(),
        "freq must run from 0 to the Nyquist rate"
    );
    let odd = symmetry == Symmetry::Odd;
    let zero_at = |g: V| g.cmp_eq(V::ZERO).all();
    if n.is_multiple_of(2) {
        assert!(odd || zero_at(gain[points - 1]), "type II needs zero gain at the Nyquist rate");
        assert!(!odd || zero_at(gain[0]), "type IV needs zero gain at DC");
    } else if odd {
        assert!(zero_at(gain[0]) && zero_at(gain[points - 1]), "type III needs zero gain at DC and Nyquist");
    }
    let nfreqs = nfreqs.unwrap_or(1 + n.next_power_of_two());
    assert!(nfreqs > n, "nfreqs must exceed the number of taps");
    let m = nfreqs - 1;
    let alpha = half_int::<V>(n - 1);
    let inv_m = V::ONE / int::<V>(m);
    taps.fill(V::ZERO);
    for k in 0..=m {
        // Grid frequency k / m of the Nyquist rate.
        let x = int::<V>(k) * inv_m * nyq;
        let g = interpolate(freq, gain, x);
        // Trapezoid weights of the real inverse DFT of length 2 m.
        let g = if k == 0 || k == m { g } else { g + g };
        let km = int::<V>(k) * inv_m;
        for (i, h) in taps.iter_mut().enumerate() {
            let arg = km * (int::<V>(i) - alpha);
            *h = if odd { (-g).mul_adde(arg.sin_pi(), *h) } else { g.mul_adde(arg.cos_pi(), *h) };
        }
    }
    let scale = V::HALF * inv_m;
    for (i, h) in taps.iter_mut().enumerate() {
        let w = window.map_or(V::ONE, |w| taper(w, i, n));
        *h = *h * scale * w;
    }
    mirror(taps, odd);
}

/// Copies the first half of `taps` onto the second (negated for odd symmetry), so the
/// symmetry is exact. An odd-symmetric centre tap is zero.
#[inline(always)]
fn mirror<V: FloatVector>(taps: &mut [V], odd: bool) {
    let n = taps.len();
    for i in 0..n / 2 {
        taps[n - 1 - i] = if odd { -taps[i] } else { taps[i] };
    }
    if odd && n % 2 == 1 {
        taps[n / 2] = V::ZERO;
    }
}

/// The gain at `x` (per lane) on the piecewise-linear curve through (`freq`, `gain`), and
/// at a jump (a frequency given twice) the mean of the two sides.
#[inline(always)]
fn interpolate<V: FloatVector>(freq: &[V], gain: &[V], x: V) -> V {
    let mut g = V::ZERO;
    for i in 0..freq.len() - 1 {
        let (lo, hi) = (freq[i], freq[i + 1]);
        let width = hi - lo;
        let inside = x.cmp_ge(lo) & x.cmp_le(hi) & width.cmp_gt(V::ZERO);
        let t = (x - lo) / width.cmp_gt(V::ZERO).select(width, V::ONE);
        g = inside.select(t.mul_adde(gain[i + 1] - gain[i], gain[i]), g);
    }
    for i in 0..freq.len() - 1 {
        let jump = x.cmp_eq(freq[i]) & x.cmp_eq(freq[i + 1]);
        g = jump.select((gain[i] + gain[i + 1]) * V::HALF, g);
    }
    g
}

/// The symmetric window `window` at tap `i` of `n`.
#[inline(always)]
#[thermite::no_panic]
fn taper<V: TranscendentalMathWithPolicy>(window: DesignWindow<V>, i: usize, n: usize) -> V {
    let t = if n == 1 { V::HALF } else { int::<V>(i) / int::<V>(n - 1) };
    match window {
        DesignWindow::Shape(w) => window_p::<V, DefaultPolicy>(w, t),
        DesignWindow::Kaiser(beta) => kaiser(beta, t),
    }
}

#[inline(always)]
#[thermite::no_panic]
fn int<V: FloatVector>(n: usize) -> V {
    V::splat(<V::Element as FloatElement>::from_int(n as thermite::LargeInt))
}

/// `n / 2`.
#[inline(always)]
#[thermite::no_panic]
fn half_int<V: FloatVector>(n: usize) -> V {
    int::<V>(n) * V::HALF
}

#[inline(always)]
#[thermite::no_panic]
fn sint<E: FloatElement>(n: usize) -> E {
    E::from_int(n as thermite::LargeInt)
}
