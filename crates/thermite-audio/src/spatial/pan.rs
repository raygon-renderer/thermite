//! Stereo panning.

use thermite::math::TranscendentalMathWithPolicy;
use thermite::math::policy::{DefaultPolicy, Policy};

use thermite::prelude::*;

/// Equal-power pan weights `(left, right)` for `pan` in -1 (left) ... 1 (right):
/// `angle = (pan + 1) pi / 4`, weights `(cos angle, sin angle)`.
#[inline(always)]
#[thermite::no_panic]
pub fn pan_weights_p<V: TranscendentalMathWithPolicy, P: Policy>(pan: V) -> (V, V) {
    let (sin, cos) = ((pan.clamp(-V::ONE, V::ONE) + V::ONE) * V::FRAC_PI_4).sin_cos_p::<P>();
    (cos, sin)
}

/// [`pan_weights_p`] under the default policy.
#[inline(always)]
#[thermite::no_panic]
pub fn pan_weights<V: TranscendentalMathWithPolicy>(pan: V) -> (V, V) {
    pan_weights_p::<V, DefaultPolicy>(pan)
}

/// Quadratic pan weights `(left, right)` for `pos` in -2...2 (clamped):
/// `$1 \mp \frac{3}{4} p - \frac{1}{4} p^2$`. At 0 both are 1, at -1 or 1 one side is 0
/// and the other 3/2, and beyond 1 the far side turns negative (phase-inverted), widening
/// past the speakers.
#[inline(always)]
#[thermite::no_panic]
pub fn pan_quadratic<V: FloatVector>(pos: V) -> (V, V) {
    use thermite::const_splat;
    let p = pos.max(-V::TWO).min(V::TWO);
    let base = p * p * const_splat!(ratio <V::Element>: -1 / 4) + V::ONE;
    let lin = p * const_splat!(ratio <V::Element>: 3 / 4);
    (base - lin, base + lin)
}

/// Balance that keeps both channels' content: moving `x` (-1...1) toward one side
/// fades the other side's channel down by `1 - |x|` and adds `|x|` of it into this side,
/// so at -1 or 1 both inputs come out of one channel unattenuated.
#[inline(always)]
#[thermite::no_panic]
pub fn balance_keep<V: FloatVector>(l: V, r: V, x: V) -> (V, V) {
    let left = x.cmp_lt(V::ZERO);
    let a = x.abs();
    let l2 = left.select(a.mul_adde(r, l), (V::ONE - a) * l);
    let r2 = left.select((V::ONE - a) * r, a.mul_adde(l, r));
    (l2, r2)
}

/// Mid/side encoding, `((l + r) / 2, (l - r) / 2)`.
#[inline(always)]
#[thermite::no_panic]
pub fn mid_side<V: FloatVector>(l: V, r: V) -> (V, V) {
    ((l + r) * V::HALF, (l - r) * V::HALF)
}

/// Mid/side decoding, `(m + s, m - s)`: the inverse of [`mid_side`].
#[inline(always)]
#[thermite::no_panic]
pub fn from_mid_side<V: FloatVector>(m: V, s: V) -> (V, V) {
    (m + s, m - s)
}

/// Stereo width: scales the side signal by `width` (0 = mono, 1 = unchanged, above 1
/// wider) and keeps the mid.
#[inline(always)]
#[thermite::no_panic]
pub fn stereo_width<V: FloatVector>(l: V, r: V, width: V) -> (V, V) {
    let (m, s) = mid_side(l, r);
    from_mid_side(m, s * width)
}
