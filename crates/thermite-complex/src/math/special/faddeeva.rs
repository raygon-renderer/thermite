//! The Faddeeva function `$w(z) = e^{-z^2}\operatorname{erfc}(-iz)$`.
//!
//! # Algorithm
//!
//! Weideman's rational approximation (*Computation of the complex error function*,
//! SIAM J. Numer. Anal. **31**(5), 1497-1518, 1994). For `$\operatorname{Im} z \ge 0$`,
//! with `$L = 2^{-1/4}\sqrt{N}$`:
//!
//! ```math
//! Z = \frac{L + iz}{L - iz}, \qquad
//! w(z) \approx \frac{1}{\sqrt{\pi}\,(L - iz)} + \frac{2\,P(Z)}{(L - iz)^2}
//! ```
//!
//! where `$P$` has degree `$N-1$` and **real** coefficients. This is the only method in
//! the literature that is a single branch-free closed form over the whole upper
//! half-plane, and that is why it was chosen:
//!
//! - No region split. Every competing algorithm of comparable accuracy (Humlicek's w4,
//!   Zaghloul's Algorithm 916/985, Poppe & Wijers' Algorithm 680, Al Azah &
//!   Chandler-Wilde's modified trapezoidal rules) partitions the plane, which under
//!   SIMD costs the sum of every region rather than the one that applies.
//! - **One real reciprocal.** `$L - iz = (L + y) - ix$`, so `$|L - iz| \ge L + y \ge L$`
//!   and the inversion needs no guard. See [`weideman`] for the single-reciprocal form.
//! - No transcendentals at all in the upper half-plane: no `exp`, `ln`, or `sincos`.
//! - `$|Z| \le 1$` for `$\operatorname{Im} z \ge 0$`, so the polynomial argument is
//!   confined to the closed unit disk and the Horner recurrence is well conditioned.
//!   The only pole is at `$z = -iL$`, in the lower half-plane, and the reflection
//!   evaluates at `$-z$`, so it is never approached.
//!
//! # Accuracy
//!
//! Measured against a 50-digit oracle over a grid covering `$|z|$` from `1e-8` to `1e5`
//! and `$\operatorname{Im} z$` from `0` to `30`:
//!
//! | N | 8 | 16 | 24 | 32 | 40 |
//! |---|---|----|----|----|----|
//! | max relative error | 3.1e-4 | 4.3e-7 | 4.2e-10 | 3.1e-13 | 8.7e-16 |
//!
//! Convergence is geometric, about `$10^{-0.385 N}$`. `N = 40` reaches the binary64
//! roundoff floor. `N = 48` measures no better (6.1e-16 against 8.7e-16, both at the
//! floor rather than still converging), so 40 ends the ladder and [`weideman_n`] never
//! exceeds it.
//! f32 floors at `N = 16` (~5 ulp) for the same reason.
//!
//! This error is **normwise**, relative to `$|w|$`, and uniform over the upper
//! half-plane: it does not degrade at `$\operatorname{Im} z = 0$`, and it *improves*
//! with large `$|\operatorname{Re} z|$` (2.6e-16 at `x = 1e4`, `N = 32`).
//!
//! This method is often said to "fail near the real axis". That applies to
//! `$\operatorname{Re} w$` alone, and comes from `$w$` itself rather than from the
//! approximation. On the real axis `$\operatorname{Re} w(x) = e^{-x^2}$` while
//! `$|w| \sim 1/(\sqrt{\pi}x)$`, so a uniform normwise error `$\epsilon$` becomes a
//! relative error of about `$\epsilon\,|w|/\operatorname{Re} w \approx \epsilon\,e^{x^2}/(\sqrt{\pi}x)$`
//! on the real part alone. Consumers of the complex value
//! (`erf`, `erfc`, `erfi`, Dawson) are unaffected. A Voigt profile, which _is_
//! `$\operatorname{Re} w$`, is affected, so `real_axis_w` handles that strip at
//! `Best` and above. It needs no separate Dawson kernel: on the axis
//! `$\operatorname{Im} w(x) = \frac{2}{\sqrt{\pi}}F(x)$` *is* Dawson's integral, and it
//! is the component this approximation delivers to full relative accuracy. The seed is
//! therefore already available, and only `$\operatorname{Re} w = e^{-x^2}$` has to be
//! restored.

use thermite::math::policy::{Policy, PrecisionPolicy};
use thermite::math::specialized::SpecializedCoreMath;
use thermite::math::CoreMathWithPolicy as _;
use thermite::prelude::*;
use thermite::register::FloatElement;

use crate::Complex;
use crate::math::ComplexMathWithPolicy as _;
use crate::vector::RealFloatVector;

// The coefficients, their generator (`weideman.py`) and the precision ladder live in
// `thermite-special`, which evaluates this same approximation on the imaginary axis
// (where it degenerates to real arithmetic) for `erfcx`. This crate depends on that one
// rather than the reverse, so the shared half sits on that side of the edge.
//
// Re-exported rather than merely imported: they appear in this module's public
// signatures, and callers within this crate reach them through here.
pub use thermite_special::tables::weideman::{Weideman, WeidemanTables, weideman_n};

/// Horner over **real** coefficients at a complex argument, leading-term-first.
///
/// [`poly_rev`](thermite::math::CoreMath::poly_rev) over [`Primal`](thermite::math::Primal)
/// coefficients does the same job generically and emits the same arithmetic, but its coefficients are
/// pre-splatted *vectors*: at `N = 40` this loop does not unroll, so the table would have
/// to be materialized at 32 bytes per term instead of broadcast from 8. Hence the
/// hand-written form with element coefficients. See `probes/poly_primal_probe`. The
/// iteration order matches `poly_rev`'s.
///
/// `N` is a literal at every call site (the ladder in [`faddeeva_w`] instantiates it as
/// one of 8/16/24/32/40), which is what lets the trip count and the coefficient loads
/// fold.
#[inline(always)]
#[thermite::no_panic]
fn horner_real<P: Policy, E, PE, V, const N: usize>(z: Complex<V>, a: &[PE; N]) -> Complex<V>
where
    E: FloatElement,
    PE: FloatElement,
    V: RealFloatVector<Element = E> + SpecializedCoreMath<E>,
    V::Primal: GenericVector<Element = PE>,
{
    let (zr, zi) = (z.re, z.im);

    let Some((&first, rest)) = a.split_first() else {
        return Complex::ZERO;
    };

    // p = p*z + c, with c real:
    //   re = p.re*zr - p.im*zi + c
    //   im = p.re*zi + p.im*zr
    let mut re = V::from_primal(<V::Primal as GenericVector>::splat(first));
    let mut im = V::ZERO;

    for &ci in rest {
        // `c` stays in the PRIMAL, so a composite adds it to its value component only.
        // The coefficient rides inside the negated FMA rather than being added after,
        // which saves one instruction and one rounding per term. See `mul_add_primal`.
        let c = <V::Primal as GenericVector>::splat(ci);
        let next_re = re.mul_adde(zr, im.nmul_add_primal::<P>(zi, c));
        let next_im = re.mul_adde(zi, im * zr);

        re = next_re;
        im = next_im;
    }

    Complex::new(re, im)
}

/// `w(z)` by the `N`-term Weideman approximation. **Valid only for `Im z >= 0`.**
///
/// Written to need exactly one real reciprocal:
///
/// ```text
/// r = 1/(L - iz)              -- Complex::rcp, i.e. conj(d)/|d|^2
/// Z = (L + iz) * r
/// w = (2*P(Z)*r + 1/sqrt(pi)) * r
/// ```
///
/// The factor 2 is applied as `pr + pr` rather than folded into the table, so the
/// coefficients stay byte-identical to `cef.m`'s output for review. Doubling is exact,
/// and a complex add costs the same as a complex scale.
#[inline(always)]
#[thermite::no_panic]
pub fn weideman_with<P: Policy, E, PE, V, const N: usize>(z: Complex<V>, l: PE, a: &[PE; N]) -> Complex<V>
where
    E: FloatElement,
    PE: FloatElement,
    V: RealFloatVector<Element = E> + SpecializedCoreMath<E>,
    V::Primal: GenericVector<Element = PE>,
{
    // `l` and `a` are a matched pair from one `Weideman<N>` impl and must come from the
    // same element; both are therefore in the primal.
    let l = V::from_primal(<V::Primal as GenericVector>::splat(l));

    // L - iz = (L + y) - ix  and  L + iz = (L - y) + ix
    let r = Complex::new(l + z.im, -z.re).approx_reciprocal_p::<P>();
    let zz = Complex::new(l - z.im, z.re) * r;

    let pr = horner_real::<P, E, PE, V, N>(zz, a) * r;

    (pr + pr + V::FRAC_1_SQRT_PI) * r
}

/// [`weideman_with`], taking the table from the element's own [`Weideman`] impl.
#[inline(always)]
#[thermite::no_panic]
pub fn weideman<P: Policy, E, PE, V, const N: usize>(z: Complex<V>) -> Complex<V>
where
    E: FloatElement,
    PE: FloatElement + Weideman<N>,
    V: RealFloatVector<Element = E> + SpecializedCoreMath<E>,
    V::Primal: GenericVector<Element = PE>,
{
    weideman_with::<P, E, PE, V, N>(z, <PE as Weideman<N>>::L, &<PE as Weideman<N>>::A)
}

/// `w(z)` near the real axis, where the direct evaluation loses the real part.
///
/// `$\operatorname{Re} w$` is not recoverable from a normwise-accurate evaluation there:
/// at `$z = -8$` the true value is `$e^{-64} = 1.6 \times 10^{-28}$` while the noise floor
/// `$\epsilon|w|$` is `$1.6 \times 10^{-17}$`, eleven orders above it. Every intermediate
/// is a normal number (the smallest is 0.07), so this is lost information, not underflow,
/// and no rearrangement of the same expression recovers it.
///
/// So the real part is taken from its exact closed form on the axis, and the imaginary part
/// from the direct evaluation on the axis, where it is reliable:
///
/// ```text
/// a_0 = exp(-x^2) + i*Im w(x, 0)
/// ```
///
/// `$\operatorname{Im} w(x) = \frac{2}{\sqrt{\pi}}F(x)$` is Dawson's integral, and out on
/// the axis it makes up nearly all of `$|w|$`, so Weideman delivers it to full relative
/// accuracy (measured 1e-13 at N=32, 6e-16 at N=40 against a 50-digit oracle). No separate
/// Dawson kernel is needed, since the existing kernel already produces the value.
///
/// Stepping off the axis uses `$w'(z) = -2zw + 2i/\sqrt{\pi}$` differentiated `n` times,
/// which gives `$a_{n+1} = -2(x a_n + a_{n-1})/(n+1)$`. Folding `$(iy)^n$` into the terms
/// as `$b_n = a_n (iy)^n$` turns that into a recursion with no complex powers and no
/// divisions:
///
/// ```text
/// b_{n+1} = (-2/(n+1)) * (x*(iy)*b_n - y^2*b_{n-1})
/// ```
///
/// Four terms, and deliberately not more. The series is asymptotic rather than
/// convergent once `$xy$` grows, so outside the gate extra terms make it _worse_. At
/// `$x = 10^6, y = 10^{-5}$`, four give 3e-3 and twelve give 9.0. Inside the gate,
/// terms beyond the fourth contribute nothing measurable.
///
/// # Cost
///
/// A second [`weideman`] evaluation, at `$(x, 0)$`, plus one `exp` and two recursion
/// steps. The second evaluation is not avoidable: seeding from the imaginary part of the
/// `$(x, y)$` evaluation already in hand drifts by about `$0.02y$` relative, which is fine
/// at `$y = 10^{-8}$` and useless by `$y = 10^{-2}$`.
#[inline(always)]
#[thermite::no_panic]
fn real_axis_w<P: Policy, E, PE, V, const N: usize>(x: V, y: V, l: PE, a: &[PE; N]) -> Complex<V>
where
    E: FloatElement,
    PE: FloatElement,
    V: RealFloatVector<Element = E> + SpecializedCoreMath<E>,
    V::Primal: GenericVector<Element = PE>,
{
    let on_axis = weideman_with::<P, E, PE, V, N>(Complex::new(x, V::ZERO), l, a);

    // b_0 = w(x, 0), with the real part replaced by its exact value `e^{-x^2}`. Only
    // `Best` reaches here, so the square's rounding is always carried: at x = 26
    // `exp(fl(-x^2))` alone is 340 half-ulps off.
    let b0 = Complex::new(super::two_word::exp_neg_square_real::<P, V>(x), on_axis.im);

    // b_1 = a_1 * (iy), a_1 = w'(x) = -2x*b_0 + 2i/sqrt(pi). The 2x is real, so the
    // scale-and-subtract is the componentwise FMA.
    let mut a1 = b0.nmul_adde(x + x, Complex::new(V::ZERO, V::FRAC_2_SQRT_PI));

    // `Im a_1 = 2/sqrt(pi) - 2x Im w(x)` cancels: `2x Im w(x) = (2/sqrt(pi)) 2x D(x)` with
    // `D` Dawson's integral, and `2x D(x) = 1 + u + 3u^2 + 15u^3 + ...`, `u = 1/(2x^2)`,
    // so the difference is `u` of the operands and the subtraction loses `2x^2`: at
    // x = 26 that is 1352 ulp of `Re w` in the far wing, where `Re w ~ y Im a_1` is
    // the Lorentzian tail a Voigt profile is made of.
    //
    // - Past |x| = 8, the asymptotic series is exact to working precision in 20 terms
    //   (smallest term sits at k = x^2): `Im a_1 = -(2/sqrt(pi)) sum_{k>=1} (2k-1)!! u^k`.
    // - On 3 <= |x| < 8 (above Average precision), the y -> 0 derivative of Algorithm 916's
    //   Poisson summation at exact binary step a = 1/2 (remainder e^{-4*pi^2} ~ 7.2e-18)
    //   evaluates `-Im a_1` directly with strictly positive terms and no cancellation:
    //   `-Im a_1(x) = (x^2/pi - K) e^{-x^2} + (2/pi) sum_{m != 0} e^{-(m/2 - |x|)^2} / m^2`,
    //   with `K = 2/sqrt(pi) + (4/pi) sum_{n>=1} e^{-n^2/4} / n^2` and `e^{-x^2}` reused
    //   from `b0.re`.
    // - Below |x| = 3, `e^{-x^2}` dominates `Re w` and the direct form holds to a few ulp.
    let ax = x.abs();
    let eight: V = thermite::const_splat!(int <E>: 8);
    let far = ax.cmp_ge(eight);

    if const { P::POLICY.precision.gt(PrecisionPolicy::Average) } {
        let three: V = thermite::const_splat!(int <E>: 3);
        let mid = ax.cmp_ge(three) & !far;

        if thermite::unlikely(mid.any()) {
            let four: V = thermite::const_splat!(int <E>: 4);
            let ax_m = mid.select(ax, four);
            let n0 = (ax_m + ax_m).round();
            let dx = ax_m - n0 * V::HALF;

            let e_dx2 = (-(dx * dx)).exp_p::<P>();
            let ep = dx.exp_p::<P>();

            // Batch-invert `ep` and `n0^2` in one division (`ep` in [0.78, 1.29], `n0^2` in [36, 256]).
            let n0_sq = n0 * n0;
            let inv0 = V::ONE / (ep * n0_sq);
            let em = inv0 * n0_sq;
            let mut s = inv0 * ep;

            // Paired terms m = n0 +/- k with batch inversion (2 steps per division).
            // 7 pairs (k <= 14, e^{-49} ~ 5e-22) for f64; 5 pairs (k <= 10, e^{-25} ~ 1.4e-11) for f32.
            let pairs: thermite::LargeInt = if const { core::mem::size_of::<PE>() <= 4 } { 5 } else { 7 };
            let e_neg_h: V = thermite::const_splat!(ratio <E>: 2_731_571_253_070_597, 1 << 52); // exp(-1/2)
            let mut q: V = thermite::const_splat!(ratio <E>: 7_014_813_832_872_459, 1 << 53); // exp(-1/4)
            let mut ek2 = V::ONE;
            let mut pk = V::ONE;
            let mut mk = V::ONE;
            let mut k = V::ONE;

            let mut p: thermite::LargeInt = 0;
            while p < pairs {
                ek2 *= q;
                q *= e_neg_h;
                let ek2_1 = ek2;
                pk *= ep;
                mk *= em;
                let mp1 = n0 + k;
                let mm1 = n0 - k;
                let dp1 = mp1 * mp1;
                let mm1_nz = mm1.cmp_ne(V::ZERO);
                let dm1 = mm1_nz.select(mm1 * mm1, V::ONE);
                let mks1 = mm1_nz.select(mk, V::ZERO);
                let num1 = pk.mul_adde(dm1, mks1 * dp1);
                let den1 = dp1 * dm1;
                k += V::ONE;

                ek2 *= q;
                q *= e_neg_h;
                let ek2_2 = ek2;
                pk *= ep;
                mk *= em;
                let mp2 = n0 + k;
                let mm2 = n0 - k;
                let dp2 = mp2 * mp2;
                let mm2_nz = mm2.cmp_ne(V::ZERO);
                let dm2 = mm2_nz.select(mm2 * mm2, V::ONE);
                let mks2 = mm2_nz.select(mk, V::ZERO);
                let num2 = pk.mul_adde(dm2, mks2 * dp2);
                let den2 = dp2 * dm2;
                k += V::ONE;

                let inv_pair = V::ONE / (den1 * den2);
                let pair_num = (ek2_1 * num1).mul_adde(den2, (ek2_2 * num2) * den1);
                s = pair_num.mul_adde(inv_pair, s);

                p += 1;
            }

            // K = 2/sqrt(pi) + (4/pi) * sum_{n>=1} exp(-n^2/4) / n^2
            let k_const: V = thermite::const_splat!(ratio <E>: 2_537_271_786_276_855, 1 << 50);
            let c_term = (ax_m * ax_m).mul_adde(V::FRAC_1_PI, -k_const);
            let mid_im = -(c_term.mul_adde(b0.re, (V::FRAC_2_PI * e_dx2) * s));
            a1.im = mid.select(mid_im, a1.im);
        }
    }

    if thermite::unlikely(far.any()) {
        let x2 = x * x;
        let u = V::ONE / (x2 + x2);
        let mut term = u;
        let mut sum = u;
        let mut k: thermite::LargeInt = 2;
        while k <= 20 {
            term *= u * V::splat(<E as FloatElement>::from_int(2 * k - 1));
            sum += term;
            k += 1;
        }
        a1.im = far.select(-(V::FRAC_2_SQRT_PI * sum), a1.im);
    }
    let b1 = Complex::new(-y * a1.im, y * a1.re);

    // x*(iy)*b - y^2*prev, the bracket of the recursion. (iy)*b swaps the components
    // and negates one, so this costs four FMAs and no multiply by i.
    let c = x * y;
    let y2 = y * y;
    let bracket = |b: Complex<V>, prev: Complex<V>| {
        Complex::new(prev.re.nmul_adde(y2, -(c * b.im)), prev.im.nmul_adde(y2, c * b.re))
    };

    // n = 1: factor -2/2 = -1.  n = 2: factor -2/3.
    let b2 = -bracket(b1, b0);
    let factor: V = thermite::const_splat!(ratio <E>: -2, 3);
    let b3 = bracket(b2, b1) * factor;

    (b0 + b1) + (b2 + b3)
}

/// `w(z)` over the whole complex plane, with `N` chosen by the precision policy.
///
/// The upper half-plane is [`weideman`] directly. The lower half-plane uses the
/// reflection `$w(z) = 2e^{-z^2} - w(-z)$`, which is where the only two hazards live:
///
/// - `$e^{-z^2}$` overflows for `$\operatorname{Im} z < -\sqrt{\ln(\text{MAX})}$`
///   (about -26.64 in binary64), but `$w$` itself overflows there too, so the infinity
///   is the correct answer and is not guarded.
/// - `$e^{-z^2}$` needs `$\sin/\cos(2xy)$`, and `$2xy$` grows without bound - about
///   `2e5` radians at `$z = 10^4 - 10i$`. This is the one place in the function where
///   argument-reduction error is the *entire* error, the output range being fixed while
///   the argument is not. Accuracy in the lower half-plane at large `$|xy|$` is bounded
///   by the underlying `sincos` reduction, not by `N`.
#[inline(always)]
#[thermite::no_panic]
pub fn faddeeva_w_with<P: Policy, E, PE, V, const N: usize>(
    z: Complex<V>,
    l: PE,
    a: &[PE; N],
    huge: E,
    real_axis_y: E,
    real_axis_x: E,
) -> Complex<V>
where
    E: FloatElement,
    PE: FloatElement,
    V: RealFloatVector<Element = E> + SpecializedCoreMath<E>,
    V::Primal: GenericVector<Element = PE>,
{
    // Signed zero deliberately reads as the upper half-plane: the reflection agrees
    // there anyway, and this way the real axis never pays for an exp.
    let lower = z.im.cmp_lt(V::ZERO);

    // A conditional negation, not a blend: `neg_c` is a masked sign-bit flip, where
    // `select(-z, z)` also pays for two `blendv`s.
    let zu = Complex::new(z.re.neg_c(lower), z.im.neg_c(lower));
    let mut w = weideman_with::<P, E, PE, V, N>(zu, l, a);

    // The real-axis correction applies to the reflected point, before the reflection
    // undoes it: a lane just below the axis is just as close to it as one just above.
    if const { P::POLICY.precision.ge(PrecisionPolicy::Best) } {
        let near = zu.im.cmp_lt(V::splat(real_axis_y)) & zu.re.abs().cmp_lt(V::splat(real_axis_x));

        if thermite::unlikely(near.any()) {
            w = near.select(real_axis_w::<P, E, PE, V, N>(zu.re, zu.im, l, a), w);
        }
    }

    if const { P::POLICY.check_overflow } {
        // Past sqrt(MAX) the reciprocal's (L+y)^2 + x^2 overflows even though
        // w(z) ~ i/(sqrt(pi) z) is representable. One leading convergent covers it, with
        // the scaled reciprocal. Before the reflection, which adds the exponential.
        let h = V::splat(huge);
        let big = zu.re.abs().cmp_gt(h) | zu.im.abs().cmp_gt(h);

        if thermite::unlikely(big.any()) {
            let r = zu.finv_p::<P>() * V::FRAC_1_SQRT_PI;
            w = big.select(Complex::new(-r.im, r.re), w);
        }
    }

    let mut res = w;

    if thermite::unlikely(lower.any()) {
        // `2 e^{-z^2} - w(-z)`: the exponential dominates below the axis, and its
        // argument's rounding is `|z|^2` half-ulps of the result unless carried.
        // At every tier: the lower-half-plane lanes are the only ones paying. The
        // exponential itself follows the policy, so tiers may differ by an ulp here.
        let refl = super::two_word::exp_neg_square::<P, V>(z, z.square());
        res = lower.select(refl + refl - w, w);
    }

    res
}

/// [`faddeeva_w_with`], with `N` and the table chosen by the precision policy.
#[inline(always)]
#[thermite::no_panic]
pub fn faddeeva_w<P: Policy, E, PE, V>(z: Complex<V>) -> Complex<V>
where
    E: FloatElement + WeidemanTables,
    PE: FloatElement + WeidemanTables,
    V: RealFloatVector<Element = E> + SpecializedCoreMath<E>,
    V::Primal: GenericVector<Element = PE>,
{
    macro_rules! tier {
        ($n:literal) => {
            faddeeva_w_with::<P, E, PE, V, $n>(
                z,
                <PE as Weideman<$n>>::L,
                &<PE as Weideman<$n>>::A,
                E::HUGE,
                E::REAL_AXIS_Y,
                E::REAL_AXIS_X,
            )
        };
    }

    // Spelled out at each arm rather than bound to a `let`: a `const` block cannot
    // capture a local, even one whose initializer is itself constant.
    macro_rules! is {
        ($n:literal) => {
            const { weideman_n(P::POLICY.precision, PE::MAX_N) <= $n }
        };
    }

    if is!(8) {
        tier!(8)
    } else if is!(16) {
        tier!(16)
    } else if is!(24) {
        tier!(24)
    } else if is!(32) {
        tier!(32)
    } else {
        tier!(40)
    }
}
