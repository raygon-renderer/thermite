//! Exponentials of computed squares, with the square's rounding carried.
//!
//! `e^{-z^2}` is a factor in `erfc`, the Faddeeva reflection and the near-axis `w`.
//! Formed as `exp(fl(-z^2))` it carries the rounding of `z^2`: half an ulp of `x^2 - y^2`
//! in the modulus and of `2xy` in the phase, each a relative error of that size in the
//! result. At `|z| = 20` that is 200 ulp (measured 349 on `erfc`). The remedy
//! is the real kernels' one: the square as two words through the error-free
//! primitives, and `exp` applied to the high word with the low word folded in to first
//! order. `with_bits!` gives the primitives on any real vector type and `None` on a
//! composite, which keeps the plain form.

use thermite::math::TranscendentalMathWithPolicy as _;
use thermite::math::policy::Policy;
use thermite::prelude::*;

use crate::Complex;
use crate::math::mul_keep_zero;
use crate::vector::RealFloatVector;

/// `-z^2` as `(hi, lo)` with `hi + lo == -z^2` to second order, or `None` on a
/// composite real type.
#[inline(always)]
#[thermite::no_panic]
fn neg_square_words<V: FloatVector>(re: V, im: V) -> Option<[V; 4]> {
    thermite::with_bits!([re, im]: [V; 2] as fn(v: [W; _]) -> [V; 4] {
        let [re, im] = v;
        let (a, a_lo) = re.two_square();
        let (b, b_lo) = im.two_square();
        // Im^2 - Re^2, the negated real part, exactly as two words.
        let (d, d_lo) = b.two_diff(a);
        let d_lo = (d_lo + b_lo) - a_lo;
        // 2 Re Im: the doubling is exact, so one product residual is the whole error.
        let (p, p_lo) = (re + re).two_prod(im);
        [W::cast_into(d), W::cast_into(d_lo), W::cast_into(-p), W::cast_into(-p_lo)]
    })
}

/// `e^{hi + lo}` for a small complex `lo`: `e^{hi}` with the modulus scaled by
/// `1 + lo.re` and the phase rotated by `lo.im`, both to first order.
///
/// The modulus is `m * (1 + lo)` rather than `m + lo * m`: `m` may be infinite where the
/// answer is, and `inf - inf` is not it. Non-finite low words (a square past the
/// format, where `hi` is already the right infinity or zero) are dropped.
#[inline(always)]
#[thermite::no_panic]
fn exp_two_word<P: Policy, V: RealFloatVector>(hi_re: V, hi_im: V, lo_re: V, lo_im: V) -> Complex<V> {
    let lo_re = lo_re.is_finite().select(lo_re, V::ZERO);
    let lo_im = lo_im.is_finite().select(lo_im, V::ZERO);

    let m = hi_re.exp_p::<P>() * (V::ONE + lo_re);

    // A collapsed modulus is the origin whatever the angle, as in `from_polar`.
    let hi_im = if const { P::POLICY.check_overflow } {
        hi_im.nz(m.is_zero().bitandnot(hi_im.is_finite()))
    } else {
        hi_im
    };

    let (s, c) = hi_im.sin_cos_p::<P>();

    // e^{i(t + d)} = (c - s d) + i (s + c d) + O(d^2)
    Complex::new(
        mul_keep_zero::<P, V>(m, s.nmul_adde(lo_im, c)),
        mul_keep_zero::<P, V>(m, c.mul_adde(lo_im, s)),
    )
}

/// `e^{-z^2}` with the square's rounding carried. Falls back to `exp(-fallback)` on a
/// composite real type, where `fallback` is the caller's already-formed `z^2`.
#[inline(always)]
#[thermite::no_panic]
pub(crate) fn exp_neg_square<P: Policy, V: RealFloatVector>(z: Complex<V>, fallback: Complex<V>) -> Complex<V> {
    match neg_square_words::<V>(z.re, z.im) {
        Some([hr, lr, hi, li]) => exp_two_word::<P, V>(hr, hi, lr, li),
        None => (-fallback).exp_p::<P>(),
    }
}

/// Real `e^{-x^2}` with the square's rounding carried: `e^{-h} (1 - l)` for
/// `x^2 = h + l`. Falls back to the plain form on a composite.
#[inline(always)]
#[thermite::no_panic]
pub(crate) fn exp_neg_square_real<P: Policy, V: RealFloatVector>(x: V) -> V {
    let words = thermite::with_bits!([x]: [V; 1] as fn(v: [W; _]) -> [V; 2] {
        let (h, l) = v[0].two_square();
        [W::cast_into(h), W::cast_into(l)]
    });

    match words {
        Some([h, l]) => {
            let l = l.is_finite().select(l, V::ZERO);
            (-h).exp_p::<P>() * (V::ONE - l)
        }
        None => (-(x * x)).exp_p::<P>(),
    }
}
