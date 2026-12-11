//! Equiripple halfband filters and Hilbert transformers, by the trick of P. P.
//! Vaidyanathan and T. Q. Nguyen, "A 'trick' for the design of FIR half-band filters"
//! (IEEE Trans. Circuits Syst. 34(3), 1987).
//!
//! A halfband lowpass of `4m - 1` taps is `$H(z) = \tfrac12 [z^{-(2m-1)} + G(z^2)]$`, with
//! `G` the `2m`-tap type II filter that approximates 1 on `$[0, 2 f_p]$` (one band, no
//! stopband): type II symmetry makes `$A_G(1/2 - f) = -A_G(f)$`, so `$A_H$` is 1 on the
//! passband and 0 on the mirrored stopband, with half `G`'s ripple in each. Every other tap
//! is zero and the centre tap is exactly 1/2. Shifting the halfband up by a quarter of the
//! sample rate gives the Hilbert transformer: `$h[c + k] = 2 \sin(\pi k / 2) h_{hb}[c + k]$`.

use alloc::vec;

use thermite::math::ScalarMath;
use thermite::prelude::*;

use super::{Remez, RemezError, Symmetry, remez};

/// An equiripple halfband lowpass of `taps` taps (`taps = 4m - 1`: 3, 7, 11, ...) passing
/// `[0, pass]` and stopping `[sample_rate / 2 - pass, sample_rate / 2]` (Hz, `pass <
/// sample_rate / 4`) with equal ripple in both bands. The `deviation` is that ripple and the
/// `extremal` frequencies are the passband's. `V` is the vector type the design runs on,
/// as for [`remez`].
///
/// # Errors
///
/// As [`remez`].
///
/// # Panics
///
/// If `taps` is not `4m - 1` or `pass` is not below a quarter of the sample rate.
// RULE ZERO: scalar design; `V` only picks the width of the Remez error kernel.
pub fn halfband<V: FloatVector>(
    taps: usize,
    pass: V::Element,
    sample_rate: V::Element,
) -> Result<Remez<V::Element>, RemezError<V::Element>>
where
    V::Element: ScalarMath,
{
    halfband_in::<V::Element, V>(taps, pass, sample_rate)
}

// RULE ZERO: scalar design; `V` only picks the width of the Remez error kernel.
fn halfband_in<E: FloatElement + ScalarMath, V: FloatVector<Element = E>>(
    taps: usize,
    pass: E,
    sample_rate: E,
) -> Result<Remez<E>, RemezError<E>> {
    assert!(taps >= 3 && taps % 4 == 3, "a halfband has 4m - 1 taps");
    let four = E::from_int(4);
    assert!(pass > E::ZERO && pass * four < sample_rate, "pass must be below a quarter of the sample rate");
    let rel = pass / sample_rate;
    let g = |d: Remez<E>| {
        let mut h = vec![E::ZERO; taps];
        for (n, &t) in d.taps.iter().enumerate() {
            h[2 * n] = t * E::FRAC_1_2;
        }
        h[taps / 2] = E::FRAC_1_2;
        Remez {
            taps: h,
            deviation: d.deviation * E::FRAC_1_2,
            extremal: d.extremal.iter().map(|&f| f * E::FRAC_1_2 * sample_rate).collect(),
            iterations: d.iterations,
        }
    };
    match remez::<V>(taps.div_ceil(2), &[[E::ZERO, rel + rel]], &[[E::ONE, E::ONE]], &[E::ONE], Symmetry::Even, E::ONE) {
        Ok(d) => Ok(g(d)),
        Err(RemezError::NotConverged(d)) => Err(RemezError::NotConverged(g(d))),
        Err(e) => Err(e),
    }
}

/// An equiripple Hilbert transformer of `taps` taps (`taps = 4m - 1`: 3, 7, 11, ...),
/// `$H = -j \operatorname{sgn} \omega$` (times the delay `(taps - 1) / 2`) on `[low,
/// sample_rate / 2 - low]` (Hz, `0 < low < sample_rate / 4`): `x + j (h * x)` is the
/// analytic signal. Every other tap is zero. The `deviation` is the amplitude's peak error
/// and the `extremal` frequencies are the halfband prototype's passband ones.
///
/// # Errors
///
/// As [`remez`].
///
/// # Panics
///
/// As [`halfband`].
// RULE ZERO: scalar design; `V` only picks the width of the Remez error kernel.
pub fn hilbert<V: FloatVector>(
    taps: usize,
    low: V::Element,
    sample_rate: V::Element,
) -> Result<Remez<V::Element>, RemezError<V::Element>>
where
    V::Element: ScalarMath,
{
    hilbert_in::<V::Element, V>(taps, low, sample_rate)
}

// RULE ZERO: scalar design; `V` only picks the width of the Remez error kernel.
fn hilbert_in<E: FloatElement + ScalarMath, V: FloatVector<Element = E>>(
    taps: usize,
    low: E,
    sample_rate: E,
) -> Result<Remez<E>, RemezError<E>> {
    let four = E::from_int(4);
    assert!(low > E::ZERO && low * four < sample_rate, "low must be below a quarter of the sample rate");
    let shift = |mut d: Remez<E>| {
        let c = taps / 2;
        for (n, t) in d.taps.iter_mut().enumerate() {
            // 2 sin(pi k / 2) for k = n - c: zero for even k, +-2 for odd k.
            let k = n as isize - c as isize;
            *t = match k.rem_euclid(4) {
                1 => *t + *t,
                3 => -(*t + *t),
                _ => E::ZERO,
            };
        }
        d.deviation = d.deviation + d.deviation;
        d
    };
    match halfband::<V>(taps, sample_rate / four - low, sample_rate) {
        Ok(d) => Ok(shift(d)),
        Err(RemezError::NotConverged(d)) => Err(RemezError::NotConverged(shift(d))),
        Err(e) => Err(e),
    }
}
