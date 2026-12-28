//! Transcendental math for [`Dual`] via the chain rule.
//!
//! Rather than provide inherent methods, this implements Thermite's
//! `Specialized*Math` traits for `Dual<V, N>`. The blanket impls in
//! `thermite::math` then give `Dual` vectors the full
//! [`CoreMath`](thermite::math::CoreMath) /
//! [`TranscendentalMath`](thermite::math::TranscendentalMath) /
//! [`SpatialMath`](thermite::math::SpatialMath) /
//! [`RealMath`](thermite::math::RealMath) APIs (and their `_p` policy variants)
//! for free.
//!
//! Each primitive computes the primal with the inner vector's policy math, then
//! propagates derivatives with the chain rule `f(a + bε) = f(a) + b*f'(a)ε`.
//! Every *non*-primitive (e.g. `tan`, `sin`, `powi`, `lerp`, `smoothstep`)
//! comes from the trait defaults, which compose out of the dual arithmetic and
//! are therefore differentiated automatically.

use thermite::math::FloatConsts;
use thermite::math::algorithms::reduce_in_place;
use thermite::math::base::{Base, Base2, Base10, BaseE, Dynamic, Fixed, OnePlus, PowerBase, PowerKind};
use thermite::math::policy::{Policy, PrecisionPolicy};
use thermite::math::specialized::{
    SpecializedCoreMath, SpecializedExperimentalMath, SpecializedRealMath, SpecializedSpatialMath,
    SpecializedTranscendentalMath, pow2_scales,
};
use thermite::math::{PrimalProjection, RealMathWithPolicy};
use thermite::prelude::*;
use thermite::vector::AsFloatVectorWithBitsKernel;

use crate::Dual;
use crate::vector::DualFloatVector;

/// Inner vector requirements for the dual math library: a real float vector that
/// supports the full policy-aware math suite and float constants.
pub trait DualMathVector: DualFloatVector + RealMathWithPolicy + FloatConsts {}
impl<V> DualMathVector for V where V: DualFloatVector + RealMathWithPolicy + FloatConsts {}

#[thermite::no_panic_all]
impl<V: DualMathVector, const N: usize> PrimalProjection for Dual<V, N> {
    // A constant's derivative parts are identically zero, so tables and cached
    // coefficients live in the inner vector's primal, recursively.
    type Primal = V::Primal;

    #[inline(always)]
    fn from_primal(p: Self::Primal) -> Self {
        Self::constant(V::from_primal(p))
    }

    #[inline(always)]
    fn to_primal(self) -> Self::Primal {
        self.re.to_primal()
    }
}

#[thermite::no_panic_all]
impl<V: DualMathVector, const N: usize> SpecializedCoreMath<Dual<V::Element, N>> for Dual<V, N> {
    /// `$ab - cd$`, with the compensation on the inner real vector.
    ///
    /// A dual multiply-add rounds twice on every derivative part, so Kahan's correction
    /// term is not the residual of anything there. Instead the value is one real
    /// difference of products and each derivative part is two, by the product rule:
    ///
    /// ```math
    /// (ab - cd)' = (a b' - c d') + (a' b - c' d)
    /// ```
    ///
    /// The value part is the plain vector's own lowering, so the primal stays
    /// bit-identical.
    ///
    /// The pairing matters: `difference_of_products` is exact when its two products are
    /// equal, and for `$ab - ba$` to stay zero on the derivative each term pairs with the
    /// one it maps onto under `$c = b, d = a$`. Pairing the two `$ab$` terms together
    /// loses the zero on about 22% of inputs (100k random dual pairs).
    ///
    /// Derivative part against a 60-digit reference: mean 0.531 ulp vs naive's 0.488.
    /// Slightly worse on the mean, but the exact-zero contract is what matters.
    #[inline(always)]
    fn difference_of_products<P: Policy>(self, b: Self, c: Self, d: Self) -> Self {
        let re = self.re.difference_of_products_p::<P>(b.re, c.re, d.re);

        // Hand-rolled: `array::map` does not inline inside target_feature code.
        let mut dual = self.dual;
        let mut i = 0;
        while i < N {
            dual[i] = self.re.difference_of_products_p::<P>(b.dual[i], c.dual[i], d.re)
                + self.dual[i].difference_of_products_p::<P>(b.re, c.re, d.dual[i]);
            i += 1;
        }

        Dual { re, dual }
    }

    /// `$ab + cd$`, the companion to
    /// [`difference_of_products`](SpecializedCoreMath::difference_of_products) and the
    /// same argument.
    ///
    /// ```math
    /// (ab + cd)' = (a b' + c' d) + (c d' + a' b)
    /// ```
    ///
    /// Mirror-paired against the degenerate case `$ab + (-b)a$`, so `$c = -b, d = a$`.
    /// Derivative part over 100k random inputs: mean 0.454 ulp vs naive's 0.498.
    #[inline(always)]
    fn sum_of_products<P: Policy>(self, b: Self, c: Self, d: Self) -> Self {
        let re = self.re.sum_of_products_p::<P>(b.re, c.re, d.re);

        let mut dual = self.dual;
        let mut i = 0;
        while i < N {
            dual[i] = self.re.sum_of_products_p::<P>(b.dual[i], c.dual[i], d.re)
                + c.re.sum_of_products_p::<P>(d.dual[i], self.dual[i], b.re);
            i += 1;
        }

        Dual { re, dual }
    }

    /// The product is a full dual multiply (both operands vary), but the addend is a
    /// constant, so only the value part changes. The default would lift `a` into a
    /// `Dual` with `N` zero derivatives and add those too. `d + 0.0` does not fold to `d`
    /// (it is wrong for `-0.0`), so those adds would survive to run time.
    ///
    /// The value is the inner `mul_adde`, the same op the plain vector's default uses,
    /// so the primal stays bit-identical to the plain evaluation. A multiply followed
    /// by an add rounds twice, and measured an ulp away from the plain `Primal` polynomial on
    /// hardware with FMA (aarch64, where the scalar backend fuses).
    #[inline(always)]
    fn mul_add_primal<P: Policy>(self, m: Self, a: Self::Primal) -> Self {
        let prod = self * m;

        Dual {
            re: self.re.mul_adde(m.re, V::from_primal(a)),
            dual: prod.dual,
        }
    }

    /// As [`mul_add_primal`](SpecializedCoreMath::mul_add_primal), negated. Spelled out
    /// rather than left to the default so the derivative components are negated in place
    /// instead of `self` being negated first and the product rebuilt.
    #[inline(always)]
    fn nmul_add_primal<P: Policy>(self, m: Self, a: Self::Primal) -> Self {
        let prod = self * m;

        // Hand-rolled: `array::map` does not inline inside target_feature code and
        // falls back to scalar.
        let mut dual = prod.dual;
        let mut i = 0;
        while i < N {
            dual[i] = -dual[i];
            i += 1;
        }

        Dual {
            re: self.re.nmul_adde(m.re, V::from_primal(a)),
            dual,
        }
    }

    #[inline(always)]
    fn inverse_sqrt<P: Policy>(self) -> Self {
        let r = self.re.inverse_sqrt_p::<P>();
        // d/dx x^(-1/2) = -1/2 x^(-3/2) = -1/2 * r^3
        self.chain_singular(r, (V::HALF * r * r * r).neg())
    }
}

#[thermite::no_panic_all]
impl<V, E, const N: usize> SpecializedTranscendentalMath<Dual<E, N>> for Dual<V, N>
where
    V: DualMathVector + FloatVector<Element = E> + SpecializedTranscendentalMath<E>,
{
    #[inline(always)]
    fn sin_cos<P: Policy>(self) -> (Self, Self) {
        let (s, c) = self.re.sin_cos_p::<P>();
        (self.chain(s, c), self.chain(c, s.neg()))
    }

    // Override the `tan` default (which would be dual `sin_cos` followed by a dual
    // division). Going through the inner `tan` primitive plus the chain rule
    // `d/dx tan = 1 + tan^2` is cheaper, since it uses the element type's dedicated
    // `tan` (f32) and avoids the per-component division.
    #[inline(always)]
    fn tan<P: Policy>(self) -> Self {
        let t = self.re.tan_p::<P>();
        self.chain(t, t.mul_adde(t, V::ONE))
    }

    // The default computes `sin_cos(self * PI)`, the generic sine/cosine of x*pi
    // rather than the dedicated `sincos_pi` primitive, which is more precise at
    // multiples of pi. Derivatives: d/dx sin(pi x) = pi cos(pi x),
    // d/dx cos(pi x) = -pi sin(pi x). `sin_pi`/`cos_pi` inherit this via the default.
    #[inline(always)]
    fn sincos_pi<P: Policy>(self) -> (Self, Self) {
        let (s, c) = self.re.sincos_pi_p::<P>();
        let pi = V::PI;
        (self.chain(s, pi * c), self.chain(c, (pi * s).neg()))
    }

    // Same reasoning as `tan`: the default is `sincos_pi` + dual division.
    // d/dx tan(pi x) = pi (1 + tan^2(pi x)).
    #[inline(always)]
    fn tan_pi<P: Policy>(self) -> Self {
        let t = self.re.tan_pi_p::<P>();
        self.chain(t, V::PI * t.mul_adde(t, V::ONE))
    }

    #[inline(always)]
    fn sinh_cosh<P: Policy>(self) -> (Self, Self) {
        let (sh, ch) = self.re.sinh_cosh_p::<P>();
        (self.chain(sh, ch), self.chain(ch, sh))
    }

    #[inline(always)]
    fn tanh<P: Policy>(self) -> Self {
        let v = self.re.tanh_p::<P>();
        // d/dx tanh = 1 - tanh^2
        let mut factor = v.nmul_adde(v, V::ONE);

        // That cancels as |tanh| rounds to 1. Take sech^2 = 4q / (1 + q)^2, q = e^(-2|x|),
        // once four bits are gone (|x| past about 2).
        let tail = factor.cmp_lt(thermite::const_splat!(ratio <V::Element>: 1 / 16));
        if tail.any() {
            let a = self.re.abs();
            let q = (-(a + a)).exp_p::<P>();
            let d = V::ONE + q;
            let r = V::TWO / d;
            factor = tail.select(q * r * r, factor);
        }

        self.chain(v, factor)
    }

    #[inline(always)]
    fn asin<P: Policy>(self) -> Self {
        let v = self.re.asin_p::<P>();
        // 1 / sqrt(1 - x^2) = inverse_sqrt(1 - x^2)
        self.chain_singular(v, self.re.nmul_adde(self.re, V::ONE).inverse_sqrt_p::<P>())
    }

    #[inline(always)]
    fn acos<P: Policy>(self) -> Self {
        let v = self.re.acos_p::<P>();
        // -1 / sqrt(1 - x^2) = -inverse_sqrt(1 - x^2)
        self.chain_singular(v, self.re.nmul_adde(self.re, V::ONE).inverse_sqrt_p::<P>().neg())
    }

    #[inline(always)]
    fn atan<P: Policy>(self) -> Self {
        let v = self.re.atan_p::<P>();
        // 1 / (1 + x^2). Once x^2 overflows the slope is below the smallest normal, and the
        // approximate reciprocal of an infinity would be NaN.
        let d = self.re.mul_adde(self.re, V::ONE);
        self.chain(v, d.approx_reciprocal_p::<P>().nz(d.is_infinite()))
    }

    #[inline(always)]
    fn asinh<P: Policy>(self) -> Self {
        let v = self.re.asinh_p::<P>();
        // 1 / sqrt(x^2 + 1) = inverse_sqrt(x^2 + 1)
        self.chain(v, inverse_sqrt_square::<V, P>(self.re.mul_adde(self.re, V::ONE), self.re))
    }

    #[inline(always)]
    fn acosh<P: Policy>(self) -> Self {
        let v = self.re.acosh_p::<P>();
        // 1 / sqrt(x^2 - 1) = inverse_sqrt(x^2 - 1)
        self.chain_singular(v, inverse_sqrt_square::<V, P>(self.re.mul_sube(self.re, V::ONE), self.re))
    }

    #[inline(always)]
    fn atanh<P: Policy>(self) -> Self {
        let v = self.re.atanh_p::<P>();
        // 1 / (1 - x^2)
        self.chain_singular(v, self.re.nmul_adde(self.re, V::ONE).approx_reciprocal_p::<P>())
    }

    #[inline(always)]
    fn exp<P: Policy>(self) -> Self {
        let v = self.re.exp_p::<P>();
        self.chain(v, v)
    }

    #[inline(always)]
    fn exph<P: Policy>(self) -> Self {
        // exph(x) = 0.5 e^x, derivative = exph(x)
        let v = self.re.exph_p::<P>();
        self.chain(v, v)
    }

    #[inline(always)]
    fn exp2<P: Policy>(self) -> Self {
        let v = self.re.exp2_p::<P>();
        // d/dx 2^x = ln(2) 2^x
        self.chain(v, V::LN_2 * v)
    }

    #[inline(always)]
    fn exp10<P: Policy>(self) -> Self {
        let v = self.re.exp10_p::<P>();
        // d/dx 10^x = ln(10) 10^x
        self.chain(v, V::LN_10 * v)
    }

    #[inline(always)]
    fn exp_m1<P: Policy>(self) -> Self {
        let v = self.re.exp_m1_p::<P>();
        // d/dx (e^x - 1) = e^x = v + 1, which cancels as v tends to -1
        let mut factor = v + V::ONE;
        let tail = v.cmp_lt(-<V as FloatVector>::HALF);
        if tail.any() {
            factor = tail.select(self.re.exp_p::<P>(), factor);
        }
        self.chain(v, factor)
    }

    #[inline(always)]
    fn exp2_m1<P: Policy>(self) -> Self {
        let v = self.re.exp2_m1_p::<P>();
        // d/dx (2^x - 1) = ln(2) 2^x = ln(2) (v + 1), as in `exp_m1`
        let mut factor = v.mul_adde(V::LN_2, V::LN_2);
        let tail = v.cmp_lt(-<V as FloatVector>::HALF);
        if tail.any() {
            factor = tail.select(self.re.exp2_p::<P>() * V::LN_2, factor);
        }
        self.chain(v, factor)
    }

    #[inline(always)]
    fn exp10_m1<P: Policy>(self) -> Self {
        let v = self.re.exp10_m1_p::<P>();
        // d/dx (10^x - 1) = ln(10) 10^x = ln(10) (v + 1), as in `exp_m1`
        let mut factor = v.mul_adde(V::LN_10, V::LN_10);
        let tail = v.cmp_lt(-<V as FloatVector>::HALF);
        if tail.any() {
            factor = tail.select(self.re.exp10_p::<P>() * V::LN_10, factor);
        }
        self.chain(v, factor)
    }

    #[inline(always)]
    fn powf<P: Policy>(self, e: Self) -> Self {
        let v = self.re.powf_p::<P>(e.re);
        // d/dx x^y = y x^(y-1) = y * (x^y) / x = e.re * v / x,  d/dy x^y = x^y ln x
        let mut a = e.re * v / self.re;

        // `v / x` is 0/0 at x = 0 for y > 0. `y x^(y-1)` is the same derivative without the
        // division (0 for y > 1, y at y = 1, inf below).
        let zero = self.re.is_zero();
        if thermite::unlikely(zero.any()) {
            a = zero.select(e.re * self.re.powf_p::<P>(e.re - V::ONE), a);
            // x^0 is 1 for every x, so its slope is 0, not the `0 * inf` above.
            a = (zero & e.re.is_zero()).select(e.re, a);
        }

        // The d/dy term (x^y ln x) needs a `ln` (a full transcendental) and its
        // x<=0 NaN handling, but is only live when the exponent actually carries a
        // derivative. For the common `x.powf(const)` case every `e.dual` is zero,
        // so detect that and skip the whole d/dy term, falling back to the plain
        // base-direction chain rule.
        if thermite::likely(exponent_is_constant(e.dual)) {
            // `a` is infinite at the origin for 0 < y < 1
            return self.chain_singular(v, a);
        }

        // ln(x) is -inf/NaN for x <= 0. Zero the d/dy contribution there so a
        // finite primal (e.g. an integer exponent over a negative base) isn't
        // NaN-poisoned by `b * 0`. Where the exponent varies and x <= 0 the result
        // is already NaN via `v`/`a`, so this is safe.
        let b = (v * self.re.ln_p::<P>()).nz(self.re.cmp_le(V::ZERO));
        let mut i = 0;

        if thermite::unlikely(!a.is_finite().all()) {
            let mut r = self.chain_singular(v, a);
            while i < N {
                r.dual[i] = r.dual[i] + b * e.dual[i];
                i += 1;
            }
            return r;
        }

        let mut dual = self.dual;
        while i < N {
            // a*x' + b*y'  =  fma(a, x', b*y')
            dual[i] = a.mul_adde(self.dual[i], b * e.dual[i]);
            i += 1;
        }
        Dual { re: v, dual }
    }

    /// The reduction behind `power`: the real two-word `pow_reduce` on the values, and
    /// the derivatives of the fraction by hand. `k` is integer-valued, so it carries none.
    /// `f = y log2(b) - k` with `b = x` (or `1 + x`), so `df/dx = y / (b ln 2)` and
    /// `df/dy = log2(b)`. The `log2` is only formed when the exponent varies, as in
    /// [`powf`](Self::powf), and zeroed for `b <= 0` so a constant exponent over a
    /// negative base is not NaN-poisoned.
    #[inline(always)]
    fn pow_reduce<P: Policy, const ONE_PLUS: bool>(self, y: Self) -> (Self, Self, Self) {
        let (k, f, f_lo) = <V as SpecializedTranscendentalMath<E>>::pow_reduce::<P, ONE_PLUS>(self.re, y.re);

        let b = if const { ONE_PLUS } { self.re + V::ONE } else { self.re };
        let mut a = y.re / (b * V::LN_2);

        let zero = b.is_zero();
        if thermite::unlikely(zero.any()) {
            // The power's own slope at a zero base is 0 for y = 0 and y > 1. The value that
            // multiplies `a` later is finite there, so a zero here says the same thing where
            // the infinite `a` would give `0 * inf`.
            a = a.nz(zero & (y.re.is_zero() | y.re.cmp_gt(V::ONE)));
        }

        let mut dual = self.chain_singular(f, a).dual;
        let mut i = 0;

        if thermite::unlikely(!exponent_is_constant(y.dual)) {
            let l2 = if const { ONE_PLUS } {
                self.re.ln_1p_p::<P>() * V::LOG2_E
            } else {
                self.re.log2_p::<P>()
            };
            let l2 = l2.nz(b.cmp_le(V::ZERO));

            while i < N {
                dual[i] = l2.mul_adde(y.dual[i], dual[i]);
                i += 1;
            }
        }

        // The low word rides as a constant: the fraction's derivative covers `f + f_lo`.
        (Self::constant(k), Self { re: f, dual }, Self::constant(f_lo))
    }

    /// The real `log_reduce` on the value (so `logarithm`'s value is the real kernel's,
    /// bit for bit) and `d/dy log2(b) = 1 / (b ln 2)` on the fraction. `k` is integer-valued
    /// and carries none.
    #[inline(always)]
    fn log_reduce<P: Policy, const ONE_PLUS: bool, const NATURAL: bool>(self) -> (Self, Self) {
        let (k, f) = <V as SpecializedTranscendentalMath<E>>::log_reduce::<P, ONE_PLUS, NATURAL>(self.re);
        let b = if const { ONE_PLUS } { self.re + V::ONE } else { self.re };
        // `d/dy ln b = 1 / b`, `d/dy log2 b = log2(e) / b`.
        let factor = if const { NATURAL } { V::ONE / b } else { V::LOG2_E / b };
        (Self::constant(k), self.chain_singular(f, factor))
    }

    #[inline(always)]
    fn cbrt<P: Policy>(self) -> Self {
        let v = self.re.cbrt_p::<P>();
        // d/dx x^(1/3) = 1 / (3 x^(2/3)) = 1 / (3 v^2)
        let three: V = thermite::const_splat!(int <V::Element>: 3);
        self.chain_singular(v, (three * v * v).approx_reciprocal_p::<P>())
    }

    // The default `nth_root` runs a dual `powf` plus a Halley iteration with dual
    // division, which is very expensive. Use the inner dedicated `nth_root` for the value
    // and the chain rule: d/dx x^(1/M) = (1/M) x^(1/M - 1) = v / (M*x).
    #[inline(always)]
    fn nth_root_n<P: Policy, const M: usize>(self) -> Self {
        let v = self.re.nth_root_n_p::<P, M>();
        let m_v = V::splat(<V::Element as FloatElement>::from_int(M as thermite::LargeInt));
        // 0/0 at the origin, where the slope is 1 for the first root and infinite above it.
        let at_zero = if const { M == 1 } { V::ONE } else { V::INFINITY };
        self.chain_singular(v, self.re.is_zero().select(at_zero, v / (m_v * self.re)))
    }

    #[inline(always)]
    fn nth_root<P: Policy>(self, n: u32) -> Self {
        let v = self.re.nth_root_p::<P>(n);
        let n_v = V::splat(<V::Element as FloatElement>::from_int(n as thermite::LargeInt));
        // The origin as in `nth_root_n`
        let at_zero = if n == 1 { V::ONE } else { V::INFINITY };
        self.chain_singular(v, self.re.is_zero().select(at_zero, v / (n_v * self.re)))
    }

    #[inline(always)]
    fn ln<P: Policy>(self) -> Self {
        let v = self.re.ln_p::<P>();
        self.chain_singular(v, self.re.approx_reciprocal_p::<P>())
    }

    #[inline(always)]
    fn ln_1p<P: Policy>(self) -> Self {
        let v = self.re.ln_1p_p::<P>();
        // 1 / (1 + x)
        self.chain_singular(v, (V::ONE + self.re).approx_reciprocal_p::<P>())
    }

    #[inline(always)]
    fn log1pmx<P: Policy>(self) -> Self {
        let v = self.re.log1pmx_p::<P>();
        // d/dx [ln(1 + x) - x] = 1/(1 + x) - 1 = -x/(1 + x), taken in that closed form so
        // the derivative never forms the cancelling difference the primal exists to avoid.
        self.chain_singular(v, -self.re / (V::ONE + self.re))
    }

    #[inline(always)]
    fn log2<P: Policy>(self) -> Self {
        let v = self.re.log2_p::<P>();
        // d/dx log2(x) = 1 / (x ln 2) = log2(e) / x
        self.chain_singular(v, self.re.approx_reciprocal_p::<P>() * V::LOG2_E)
    }

    #[inline(always)]
    fn log10<P: Policy>(self) -> Self {
        let v = self.re.log10_p::<P>();
        // d/dx log10(x) = 1 / (x ln 10) = log10(e) / x
        self.chain_singular(v, self.re.approx_reciprocal_p::<P>() * V::LOG10_E)
    }

    #[inline(always)]
    fn log2_p1<P: Policy>(self) -> Self {
        let v = self.re.log2_p1_p::<P>();
        // d/dx log2(1 + x) = 1 / ((1 + x) ln 2) = log2(e) / (1 + x)
        self.chain_singular(v, (V::ONE + self.re).approx_reciprocal_p::<P>() * V::LOG2_E)
    }

    #[inline(always)]
    fn log10_p1<P: Policy>(self) -> Self {
        let v = self.re.log10_p1_p::<P>();
        // d/dx log10(1 + x) = 1 / ((1 + x) ln 10) = log10(e) / (1 + x)
        self.chain_singular(v, (V::ONE + self.re).approx_reciprocal_p::<P>() * V::LOG10_E)
    }

    #[inline(always)]
    fn log_n_n<P: Policy, const M: usize>(self) -> Self {
        let v = self.re.log_n_n_p::<P, M>();
        // d/dx log_M(x) = 1 / (x ln M)
        let ln_m = V::splat(<V::Element as FloatElement>::from_int(M as thermite::LargeInt)).ln_p::<P>();
        self.chain_singular(v, (self.re * ln_m).approx_reciprocal_p::<P>())
    }

    #[inline(always)]
    fn log_n<P: Policy>(self, n: u32) -> Self {
        let v = self.re.log_n_p::<P>(n);
        let ln_n = V::splat(<V::Element as FloatElement>::from_int(n as thermite::LargeInt)).ln_p::<P>();
        self.chain_singular(v, (self.re * ln_n).approx_reciprocal_p::<P>())
    }

    #[inline(always)]
    fn sinc<P: Policy>(self) -> Self {
        let v = self.re.sinc_p::<P>();
        // Only cos is needed for the derivative, and cos_p is a dedicated primitive on
        // f32 (cheaper than sin_cos, which would also compute the unused sine).
        let c = self.re.cos_p::<P>();
        // f(x) = sin(x)/x, f'(x) = (cos(x) - sinc(x)) / x. Near the origin both terms tend to 1
        // and the quotient cancels, so the series takes over there. See `sinc_deriv_series`.
        let quotient = (c - v) / self.re;
        let factor = match near_origin(self.re, V::ONE) {
            Some(near) => near.select(sinc_deriv_series::<V, false>(self.re), quotient),
            None => quotient,
        };
        self.chain(v, factor)
    }

    /// The trait default guards `x == 0` with a select, which is right for the value and
    /// wrong for the gradient: `x ln y` is *linear* in `x`, so `d/dx` is `ln y` at the origin
    /// like everywhere else, not the zero a select would propagate. That gradient is exactly
    /// what a cross-entropy needs at a probability that has reached zero, so it is worth the
    /// override rather than inheriting a silent zero.
    #[inline(always)]
    fn xlogy<P: Policy>(self, y: Self) -> Self {
        let v = self.re.xlogy_p::<P>(y.re);
        // d/dx = ln y, d/dy = x/y.
        let ln_y = y.re.ln_p::<P>();
        let x_over_y = self.re / y.re;

        let mut dual = self.dual;
        let mut i = 0;
        while i < N {
            dual[i] = x_over_y.mul_adde(y.dual[i], ln_y * self.dual[i]);
            i += 1;
        }

        Dual { re: v, dual }
    }

    /// [`xlogy`](Self::xlogy)'s reasoning, one argument shifted: `d/dx` is `ln(1+y)` and
    /// `d/dy` is `x/(1+y)`.
    #[inline(always)]
    fn xlog1py<P: Policy>(self, y: Self) -> Self {
        let v = self.re.xlog1py_p::<P>(y.re);
        let ln_y = y.re.ln_1p_p::<P>();
        let x_over_y = self.re / (V::ONE + y.re);

        let mut dual = self.dual;
        let mut i = 0;
        while i < N {
            dual[i] = x_over_y.mul_adde(y.dual[i], ln_y * self.dual[i]);
            i += 1;
        }

        Dual { re: v, dual }
    }

    #[inline(always)]
    fn atanhc<P: Policy>(self) -> Self {
        let v = self.re.atanhc_p::<P>();
        self.chain(v, atanhc_slope::<V, P>(self.re, v))
    }

    #[inline(always)]
    fn sinhc<P: Policy>(self) -> Self {
        let v = self.re.sinhc_p::<P>();
        let c = self.re.cosh_p::<P>();
        // f(x) = sinh(x)/x, f'(x) = (cosh(x) - sinhc(x)) / x: `sinc`'s shape and its series.
        let quotient = (c - v) / self.re;
        let factor = match near_origin(self.re, V::ONE) {
            Some(near) => near.select(sinc_deriv_series::<V, true>(self.re), quotient),
            None => quotient,
        };
        self.chain(v, factor)
    }

    // Default is `sinc(self * PI)`; use the dedicated `sinc_pi`/`cos_pi` primitives.
    // sinc_pi(x) = sin(pi x)/(pi x), f'(x) = (cos(pi x) - sinc_pi(x)) / x, which near the
    // origin is `pi sinc'(pi x)` by `sinc`'s series.
    #[inline(always)]
    fn sinc_pi<P: Policy>(self) -> Self {
        let v = self.re.sinc_pi_p::<P>();
        let c = self.re.cos_pi_p::<P>();
        let quotient = (c - v) / self.re;
        let factor = match near_origin(self.re, V::FRAC_1_PI) {
            Some(near) => near.select(V::PI * sinc_deriv_series::<V, false>(V::PI * self.re), quotient),
            None => quotient,
        };
        self.chain(v, factor)
    }

    // The default composes `ln(1 - exp(-x))` out of three dual ops, ignoring the
    // dedicated (more accurate) inner `ln1m_expnx`. Use the primitive for the
    // value and the analytic derivative g'(x) = 1/(e^x - 1) (via exp_m1).
    #[inline(always)]
    fn ln1m_expnx<P: Policy>(self) -> Self {
        let v = self.re.ln1m_expnx_p::<P>();
        self.chain_singular(v, self.re.exp_m1_p::<P>().approx_reciprocal_p::<P>())
    }

    #[inline(always)]
    fn ln1m_expnx_ext<P: Policy>(self, lnx: Self) -> Self {
        let v = self.re.ln1m_expnx_ext_p::<P>(lnx.re);
        // g(x) = ln(1 - e^(-x)),  g'(x) = 1 / (e^x - 1).
        // Use exp_m1 (= e^x - 1) instead of exp(x) - 1: same cost, but it avoids
        // catastrophic cancellation near x = 0, where the derivative blows up to 1/x.
        self.chain_singular(v, self.re.exp_m1_p::<P>().approx_reciprocal_p::<P>())
    }
}

/// `power` on a dual: reduce in dual arithmetic (the real two-word reduction on the
/// values, derivatives by hand in [`pow_reduce`](SpecializedTranscendentalMath::pow_reduce)
/// or through the dual arithmetic of a fixed base's `reduce`), finish on the real kernel,
/// and chain: `d/df` of `2^(k - shift) 2^f` (or `e^f`) is the value itself, times `ln 2`
/// in log2 units. For `M1` the value is `(b^y - 1) 2^-shift`, so `2^-shift` is put back
/// before it becomes the derivative factor.
#[thermite::no_panic_all]
impl<V, E, const N: usize> SpecializedExperimentalMath<Dual<E, N>> for Dual<V, N>
where
    E: FloatElement,
    V: DualMathVector + FloatVector<Element = E> + SpecializedExperimentalMath<E>,
{
    #[inline(always)]
    fn exponential<P: Policy, B: Base<Dual<E, N>>, const SCALE: i32, const M1: bool>(self) -> Self {
        let scale = V::splat(E::from_int(SCALE as thermite::LargeInt));
        Self::power::<P, Fixed<B>, M1>(Self::ZERO, self, Self::constant(scale))
    }

    #[inline(always)]
    fn power_reduced<P: Policy, K: PowerKind, const M1: bool>(
        x0: Self,
        y: Self,
        k: Self,
        f: Self,
        f_lo: Self,
        shift: Self,
    ) -> Self {
        let v = V::power_reduced::<P, K, M1>(x0.re, y.re, k.re, f.re, f_lo.re, shift.re);

        let u = if const { M1 } {
            // Not `v + 2^-shift`: that cancels exactly where `M1` matters (`expm1(-40)` is
            // `-1` to the last bit, and its derivative `e^-40` would read 0). The plain
            // value from the same tail instead, a second reconstruction on the rare form.
            V::power_reduced::<P, K, false>(x0.re, y.re, k.re, f.re, f_lo.re, shift.re)
        } else {
            v
        };
        let factor = if const { K::NATURAL } { u } else { u * V::LN_2 };

        f.chain(v, factor)
    }
}

/// The power kinds over a dual element: as over a real one (the core impls are
/// real-only), in dual arithmetic, so the base word carries its derivative.
#[thermite::no_panic_all]
impl<E, const N: usize> PowerBase<Dual<E, N>> for Dynamic
where
    Dual<E, N>: FloatElement,
{
    #[inline(always)]
    fn base<V: FloatVector<Element = Dual<E, N>>>(x: V) -> V {
        x
    }

    #[inline(always)]
    fn reduce<P: Policy, V>(x: V, y: V) -> (V, V, V)
    where
        V: FloatVector<Element = Dual<E, N>> + SpecializedTranscendentalMath<Dual<E, N>>,
    {
        V::pow_reduce::<P, false>(x, y)
    }

    #[inline(always)]
    fn from_log<P: Policy, V>(x: V, k: V, f: V) -> V
    where
        V: FloatVector<Element = Dual<E, N>> + SpecializedTranscendentalMath<Dual<E, N>> + FloatConsts,
    {
        thermite::math::base::dynamic_from_log::<P, V, Dual<E, N>,false>(x, k, f)
    }
}

#[thermite::no_panic_all]
impl<E, const N: usize> PowerBase<Dual<E, N>> for OnePlus
where
    Dual<E, N>: FloatElement,
{
    #[inline(always)]
    fn base<V: FloatVector<Element = Dual<E, N>>>(x: V) -> V {
        // IEEE 754 `compound` is invalid below `x = -1`, as in the real impl.
        let b = V::ONE + x;
        b.is_negative().select(V::NAN, b)
    }

    #[inline(always)]
    fn reduce<P: Policy, V>(x: V, y: V) -> (V, V, V)
    where
        V: FloatVector<Element = Dual<E, N>> + SpecializedTranscendentalMath<Dual<E, N>>,
    {
        V::pow_reduce::<P, true>(x, y)
    }

    #[inline(always)]
    fn from_log<P: Policy, V>(x: V, k: V, f: V) -> V
    where
        V: FloatVector<Element = Dual<E, N>> + SpecializedTranscendentalMath<Dual<E, N>> + FloatConsts,
    {
        thermite::math::base::dynamic_from_log::<P, V, Dual<E, N>,true>(x, k, f)
    }
}

/// The real bases over a dual element: the same Cody-Waite reductions as the real
/// impls in `thermite::math::base` (constants verbatim from there), written in the
/// dual's own arithmetic, so `r`'s derivative is `y`'s times `ln(base)` and `k`'s is
/// zero, as they should be. From the `split` tier up the fraction is two words, formed
/// as the real impl forms them, so the value is the real kernel's bit for bit.
macro_rules! impl_dual_base {
    ($($base:ident for $elem:ty { log_factor: $lf:expr, fast_max: $fm:expr, log2_base: $l2b:expr, hi: $hi:expr, lo: $lo:expr, post: $post:expr, split: $split:ident })*) => {$(
        #[thermite::no_panic_all]
        impl<const N: usize> Base<Dual<$elem, N>> for $base {
            const LOG_FACTOR: Dual<$elem, N> = Dual::constant($lf);
            const FAST_MAX_EXP: Dual<$elem, N> = Dual::constant($fm);

            #[inline(always)]
            fn reduce<P: Policy, V>(x: V) -> (V, V, V)
            where
                V: FloatVector<Element = Dual<$elem, N>>,
            {
                macro_rules! c {
                    ($v:expr) => { V::splat(Dual::<$elem, N>::constant($v)) };
                }
                let k = (x * c!($l2b)).round();
                let r1 = k.mul_adde(c!($hi), x);
                if const { P::POLICY.precision.lt(PrecisionPolicy::$split) } {
                    let r = k.mul_adde(c!($lo), r1);
                    return (k, r * c!($post), <V as FloatVector>::NEG_ZERO);
                }

                // The real reduction's two words, the same operations on the value: `k lo`
                // unrounded against `r1`, and with an FMA the product's exact error.
                let c = k * c!($lo);
                if const { $post == 1.0 } {
                    return (k, r1, c);
                }
                let post = c!($post);
                let f = r1 * post;
                if const { matches!(V::HAS_NATIVE_FMA, thermite::tribool::True) } {
                    (k, f, c.mul_adde(post, r1.mul_sub(post, f)))
                } else {
                    (k, f, c * post)
                }
            }
        }
    )*};
}

impl_dual_base! {
    BaseE for f32 { log_factor: 1.0, fast_max: 88.3, log2_base: core::f32::consts::LOG2_E, hi: -0.693359375, lo: 2.12194440e-4, post: 1.0, split: Best }
    BaseE for f64 { log_factor: 1.0, fast_max: 709.42, log2_base: core::f64::consts::LOG2_E, hi: -0.693145751953125, lo: -1.42860682030941723212e-6, post: 1.0, split: Average }
    Base10 for f32 { log_factor: core::f32::consts::LOG10_E, fast_max: 37.9, log2_base: core::f32::consts::LOG2_10, hi: -0.301025391, lo: -4.60503907e-6, post: core::f32::consts::LN_10, split: Best }
    Base10 for f64 { log_factor: core::f64::consts::LOG10_E, fast_max: 307.65, log2_base: core::f64::consts::LOG2_10, hi: -0.30102999554947019, lo: -1.1451100899212592e-10, post: core::f64::consts::LN_10, split: Average }
}

/// Base 2 needs no constants: `x - round(x)` is exact, handed on in log2 units.
macro_rules! impl_dual_base2 {
    ($($elem:ty: $lf:expr, $fm:expr;)*) => {$(
        #[thermite::no_panic_all]
        impl<const N: usize> Base<Dual<$elem, N>> for Base2 {
            const LOG_FACTOR: Dual<$elem, N> = Dual::constant($lf);
            const FAST_MAX_EXP: Dual<$elem, N> = Dual::constant($fm);

            #[inline(always)]
            fn reduce<P: Policy, V>(x: V) -> (V, V, V)
            where
                V: FloatVector<Element = Dual<$elem, N>>,
            {
                let k = x.round();
                (k, x - k, <V as FloatVector>::NEG_ZERO)
            }
        }
    )*};
}

impl_dual_base2! {
    f32: core::f32::consts::LOG2_E, 126.0;
    f64: core::f64::consts::LOG2_E, 1022.0;
}

#[thermite::no_panic_all]
impl<V: DualMathVector, const N: usize> SpecializedSpatialMath<Dual<V::Element, N>> for Dual<V, N> {
    #[inline(always)]
    fn l1_norm<P: Policy>(self) -> Self {
        self.abs()
    }

    #[inline(always)]
    fn l2_norm_squared<P: Policy>(self) -> Self {
        self * self
    }

    // The default is `sqrt(self^2)`, which on a dual is a dual square + dual sqrt
    // and yields a 0/0 = NaN derivative at the origin. For a 1-D value the L2 norm
    // is just |x|, whose derivative is sign(x).
    #[inline(always)]
    fn l2_norm<P: Policy>(self) -> Self {
        self.abs()
    }

    // The default routes through `hypot_n_recip_scaled`: scaling, dual squaring, a dual
    // sum and a dual sqrt, which is expensive and NaN-derivative at the origin. Compute
    // the primal with the dedicated inner `hypot_n`, then apply the analytic
    // gradient d/dt ||v|| = (sum_k v_k * v_k') / ||v||.
    #[inline(always)]
    fn hypot_n<P: Policy, const K: usize>(values: [Self; K]) -> Self {
        let mut re = [V::ZERO; K];
        let mut k = 0;
        while k < K {
            re[k] = values[k].re;
            k += 1;
        }

        let h = <V as thermite::math::SpatialMathWithPolicy>::hypot_n_p::<P, K>(re);
        // d||v|| is undefined at the origin: h == 0 -> 1/h = inf, dotted with the
        // zero numerator -> NaN. Pin the gradient to 0 there instead.
        let inv = h.approx_reciprocal_p::<P>().nz(h.is_zero());

        let mut dual = [V::ZERO; N];
        let mut i = 0;
        while i < N {
            let mut acc = V::ZERO;
            let mut k = 0;
            while k < K {
                acc = re[k].mul_adde(values[k].dual[i], acc);
                k += 1;
            }
            dual[i] = acc * inv;
            i += 1;
        }

        Dual { re: h, dual }
    }

    // Same structure as `hypot_n`, but for 1/||v||. d/dt (1/||v||) = -||v||^-3 * (sum_k v_k v_k').
    #[inline(always)]
    fn inv_hypot_n<P: Policy, const K: usize>(values: [Self; K]) -> Self {
        let mut re = [V::ZERO; K];
        let mut k = 0;
        while k < K {
            re[k] = values[k].re;
            k += 1;
        }

        let ih = <V as thermite::math::SpatialMathWithPolicy>::inv_hypot_n_p::<P, K>(re);
        // -1/||v||^3, undefined at the origin, where ih is infinite: pin the gradient to 0
        // there. The three factors go in one at a time, since the cube overflows long
        // before the gradient does.
        let r = ih.nz(ih.is_infinite());

        let mut dual = [V::ZERO; N];
        let mut i = 0;
        while i < N {
            let mut acc = V::ZERO;
            let mut k = 0;
            while k < K {
                acc = re[k].mul_adde(values[k].dual[i], acc);
                k += 1;
            }
            dual[i] = (acc * r * r * r).neg();
            i += 1;
        }

        Dual { re: ih, dual }
    }

    /// The runtime-length [`hypot_n`](Self::hypot_n), overridden for the same reason.
    ///
    /// The trait default is a dual square, a dual sum and a dual sqrt, whose gradient is
    /// `0/0` at the origin, the exact failure the const override exists to avoid, so it
    /// has to be avoided here too rather than inherited. Same analytic gradient,
    /// `d/dt ||v|| = (sum_k v_k v_k') / ||v||`, over a runtime length.
    #[inline(always)]
    fn hypot_s<P: Policy>(values: &[Self]) -> Self {
        slice_hypot::<V, N, P, false>(values)
    }

    /// The runtime-length [`inv_hypot_n`](Self::inv_hypot_n). See [`hypot_s`](Self::hypot_s).
    #[inline(always)]
    fn inv_hypot_s<P: Policy>(values: &[Self]) -> Self {
        slice_hypot::<V, N, P, true>(values)
    }
}

#[thermite::no_panic_all]
impl<V, E, const N: usize> SpecializedRealMath<Dual<E, N>> for Dual<V, N>
where
    V: DualMathVector + FloatVector<Element = E> + SpecializedTranscendentalMath<E>,
{
    #[inline(always)]
    fn atan2<P: Policy>(self, x: Self) -> Self {
        let v = self.re.atan2_p::<P>(x.re);
        // d/da atan2(a,b) = b/(a^2+b^2); d/db = -a/(a^2+b^2)
        //
        // Scaled by the larger magnitude, since the squares leave the exponent range long
        // before the gradient does. It is undefined at the origin and pinned to 0 there, as
        // in `hypot_n`, and it is 0 at infinity.
        let m = self.re.abs().max(x.re.abs());
        let degenerate = m.is_zero() | m.is_infinite();
        let s = (V::ONE / m).nz(degenerate);

        let a = self.re.nz(degenerate) * s;
        let b = x.re.nz(degenerate) * s;
        let denom = degenerate.select(V::ONE, a.mul_adde(a, b * b));
        let inv = denom.approx_reciprocal_p::<P>() * s;

        let mut dual = self.dual;
        let mut i = 0;
        while i < N {
            // (b*a' - a*b') / denom  =  fnma(a, b', b*a') * (1/denom)
            dual[i] = a.nmul_adde(x.dual[i], b * self.dual[i]) * inv;
            i += 1;
        }
        Dual { re: v, dual }
    }

    // The defaults below select or compare their way around a limit point, which drops the
    // slope there. Each takes the inner value and its closed-form gradient instead.

    /// `d/dx (-x ln x) = -(ln x + 1)`, `+inf` at the origin and 0 where the value is the
    /// constant `-inf`.
    #[inline(always)]
    fn entr<P: Policy>(self) -> Self {
        let v = self.re.entr_p::<P>();
        let factor = -(self.re.ln_p::<P>() + V::ONE);
        self.chain_singular(v, factor.nz(self.re.cmp_lt(V::ZERO)))
    }

    /// `d/dx = ln(x/y) + 1`, `d/dy = -x/y`, and 0 where the value is the constant `+inf`.
    #[inline(always)]
    fn rel_entr<P: Policy>(self, y: Self) -> Self {
        let v = self.re.rel_entr_p::<P>(y.re);
        let (ln_ratio, ratio, outside) = entropy_slopes::<V, P>(self.re, y.re, v);

        let mut r = self.chain_singular(v, (ln_ratio + V::ONE).nz(outside));
        let dy = ratio.neg().nz(outside);
        let mut i = 0;
        while i < N {
            r.dual[i] = dy.mul_adde(y.dual[i], r.dual[i]);
            i += 1;
        }
        r
    }

    /// `d/dx = ln(x/y)`, `d/dy = 1 - x/y`, and 0 where the value is the constant `+inf`.
    #[inline(always)]
    fn kl_div<P: Policy>(self, y: Self) -> Self {
        let v = self.re.kl_div_p::<P>(y.re);
        let rel = self.re.rel_entr_p::<P>(y.re);
        let (ln_ratio, ratio, outside) = entropy_slopes::<V, P>(self.re, y.re, rel);

        let mut r = self.chain_singular(v, ln_ratio.nz(outside));
        let dy = (V::ONE - ratio).nz(outside);
        let mut i = 0;
        while i < N {
            r.dual[i] = dy.mul_adde(y.dual[i], r.dual[i]);
            i += 1;
        }
        r
    }

    /// From `L = (x + y) / (2 A(f))` with `A = atanhc` and `f = (x - y)/(x + y)`:
    /// `dL/dx = (1 - (1 - f) A'/A) / (2 A)` and `dL/dy = (1 + (1 + f) A'/A) / (2 A)`, both
    /// 1/2 on the diagonal.
    #[inline(always)]
    fn logmean<P: Policy>(self, other: Self) -> Self {
        let v = self.re.logmean_p::<P>(other.re);

        let s = self.re + other.re;
        let f = (self.re - other.re) / s.is_zero().select(V::ONE, s);

        let a = f.atanhc_p::<P>();
        let ratio = atanhc_slope::<V, P>(f, a) / a;
        let half_rcp = <V as FloatVector>::HALF / a;

        let dx = (V::ONE - f).nmul_adde(ratio, V::ONE) * half_rcp;
        let dy = (V::ONE + f).mul_adde(ratio, V::ONE) * half_rcp;

        let mut dual = self.dual;
        let mut i = 0;
        while i < N {
            dual[i] = dx.mul_adde(self.dual[i], dy * other.dual[i]);
            i += 1;
        }
        Dual { re: v, dual }
    }

    /// The weights are the logistic sigmoids of `+-(a - b)`, from one `e^{-|a - b|}`.
    #[inline(always)]
    fn logaddexp<P: Policy>(self, other: Self) -> Self {
        let v = self.re.logaddexp_p::<P>(other.re);

        // Two equal infinities share the weight like any other tie.
        let d = self.re - other.re;
        let d = d.nz(self.re.is_infinite() & self.re.cmp_eq(other.re));

        let e = d.abs().neg().exp_p::<P>();
        let hi = V::ONE / (V::ONE + e);
        let lo = e * hi;

        let swap = d.cmp_lt(V::ZERO);
        let wa = swap.select(lo, hi);
        let wb = swap.select(hi, lo);

        let mut dual = self.dual;
        let mut i = 0;
        while i < N {
            dual[i] = wa.mul_adde(self.dual[i], wb * other.dual[i]);
            i += 1;
        }
        Dual { re: v, dual }
    }

    #[inline(always)]
    fn logsumexp<P: Policy>(values: &[Self]) -> Self {
        match values {
            [x] => *x,
            [a, b] => <Self as SpecializedRealMath<Dual<E, N>>>::logaddexp::<P>(*a, *b),
            _ => logsumexp_softmax::<V, N, P>(values),
        }
    }

    #[inline(always)]
    fn logsumexp_n<P: Policy, const M: usize>(values: [Self; M]) -> Self {
        if const { M == 2 } {
            return <Self as SpecializedRealMath<Dual<E, N>>>::logaddexp::<P>(values[0], values[1]);
        }

        let mut re = [V::ZERO; M];
        let mut k = 0;
        while k < M {
            re[k] = values[k].re;
            k += 1;
        }

        // The value is the inner vector's own, the gradient the shared one.
        Dual {
            re: V::logsumexp_n_p::<P, M>(re),
            dual: logsumexp_softmax::<V, N, P>(&values).dual,
        }
    }

    // For N >= 3 the default runs a Newton iteration (with a derivative-damping clamp and
    // tolerance branching), so differentiating _through_ it would corrupt the dual parts.
    // Instead compute the value with the inner scalar-Newton primitive and apply the
    // implicit-function-theorem derivative: for `t = smoothstep^{-1}(y)`, `dt/dy = 1 / smoothstep'(t)`.
    // `smoothstep_derivative` already carries the `1/(b-a)` edge factor, so its reciprocal is the
    // exact `dt/dy` even with edges (which are treated as constant parameters here).
    #[inline(always)]
    fn inverse_smoothstep<P: Policy, const M: usize>(y: Self, edges: Option<(Self, Self)>) -> Self {
        let edges_re = edges.map(|(a, b)| (a.re, b.re));
        let t = y.re.inverse_smoothstep_p::<P, M>(edges_re);
        let dprime = t.smoothstep_derivative_p::<P, M>(edges_re);
        y.chain(t, dprime.approx_reciprocal_p::<P>())
    }
}
/// Whether every derivative component of an exponent is zero, i.e. the exponent is a
/// constant. Bit-capable backends do it as one OR-reduce of the partials' bits. Types
/// without bit access (`Compensated`, a nested dual) test every component of each partial.
#[inline(always)]
#[thermite::no_panic]
pub(crate) fn exponent_is_constant<V: DualMathVector, const N: usize>(dual: [V; N]) -> bool {
    // The kernel below reads `v[0]`.
    if const { N == 0 } {
        return true;
    }

    /// Kernel for [`FloatVector::with_bits`]: bitwise-OR all `N` exponent-derivative
    /// components into one accumulator (a [`FloatVectorWithBits`] is a
    /// [`BitwiseVector`], so `|` applies directly to the floats) and report whether
    /// it is all-zero. Returns `None` on backends without bit access.
    struct ExpIsConstKernel;

    #[thermite::no_panic_all]
    impl<O: FloatVector, const N: usize> AsFloatVectorWithBitsKernel<O, N> for ExpIsConstKernel {
        type Output = bool;

        #[inline(always)]
        fn with_bits<
            W: FloatVectorWithBits<
                    Element = O::Element,
                    Lanes = O::Lanes,
                    Mask = O::Mask,
                    Signed = O::Signed,
                    Unsigned = O::Unsigned,
                    ExtendedPrecision = O::ExtendedPrecision,
                > + CastVector<O>,
        >(
            self,
            mut v: [W; N],
        ) -> bool {
            reduce_in_place(&mut v, |x, y| x | y);
            v[0].is_all_zero()
        }
    }

    match <V as FloatVector>::with_bits(dual, ExpIsConstKernel) {
        Some(is_const) => is_const,
        None => {
            let mut is_const = true;
            let mut i = 0;
            while i < N {
                is_const &= all_components_zero(dual[i]);
                i += 1;
            }
            is_const
        }
    }
}

/// [`Dual::hypot_n`]/[`Dual::inv_hypot_n`] over a runtime length.
///
/// Same two steps as the const forms (the primal from the inner real kernel, then the
/// analytic gradient), with the array passes rewritten as slice passes. The primal is
/// computed inline rather than by calling `V::hypot_s`, because the `re` parts of a
/// `&[Dual]` are not a contiguous `&[V]` and there is no buffer to make them one. That
/// inline form is `generic::hypot_slice_pow2_scaled`'s: max, scale, sum of scaled squares,
/// root, with `INV` fused into `inverse_sqrt` so the norm is never formed. Where `V` has bit
/// access the value is bit-identical to `V::hypot_s`. Other inner types (`Compensated`, a
/// nested dual) scale by dividing by the largest magnitude.
#[inline(always)]
#[thermite::no_panic]
fn slice_hypot<V: DualMathVector, const N: usize, P: Policy, const INV: bool>(values: &[Dual<V, N>]) -> Dual<V, N> {
    let Some((&first, rest)) = values.split_first() else {
        // The empty norm is 0 (and 1/0 is infinity), with a zero gradient either way.
        let re = if INV { V::INFINITY } else { V::ZERO };
        return Dual { re, dual: [V::ZERO; N] };
    };

    let mut max_abs = first.re.abs();
    for &v in rest {
        max_abs = max_abs.max(v.re.abs());
    }

    // An exact power of two near `1 / max_abs`, and its inverse.
    let pow2 = thermite::with_bits!([max_abs]: [V; 1] as fn(v: [W; _]) -> [V; 2] {
        let [m] = v;
        let (s, is) = pow2_scales::<W, W::Element>(m);
        [W::cast_into(s), W::cast_into(is)]
    });

    let (scale, unscale) = match pow2 {
        Some([s, is]) => (s, is),
        // A zero max would make every term 0/0; scaling by 1 gives a zero sum instead. A true
        // division, since the estimate flushes to 0 for the largest magnitudes.
        None => (max_abs.cmp_eq(V::ZERO).select(V::ONE, V::ONE / max_abs), max_abs),
    };

    let mut acc = V::ZERO;
    for &v in values {
        let u = v.re * scale;
        acc = u.mul_adde(u, acc);
    }

    // `h` is the norm and `ih` its inverse, exactly one of which is ever formed: the
    // inverse direction keeps the scaling and the root fused, so it stays representable at
    // magnitudes where the norm itself would overflow.
    let (mut re, factor) = if INV {
        // One element is a plain reciprocal, as in `V::inv_hypot_s`.
        let ih = if rest.is_empty() {
            max_abs.approx_reciprocal_p::<P>()
        } else {
            scale.approx_div_sqrt_p::<P>(acc)
        };

        // d/dt (1/||v||) = -||v||^-3 (sum_k v_k v_k'). Undefined at the origin, where `ih`
        // is infinite, so the gradient is pinned to 0 there. The loop below puts the other
        // two factors in one at a time, since the cube overflows long before the gradient.
        (ih, ih.nz(ih.is_infinite()))
    } else {
        let h = acc.sqrt() * unscale;

        // d||v|| is undefined at the origin: 1/h is infinite there and the numerator is
        // zero, so pin the gradient to 0 instead of taking 0 * inf.
        (h, h.approx_reciprocal_p::<P>().nz(h.is_zero()))
    };

    if const { P::POLICY.check_overflow } {
        // Scaling an infinite element is `inf * 0`, but the norm is infinite whatever the
        // other elements are.
        let mut any_inf = first.re.is_infinite();
        for &v in rest {
            any_inf |= v.re.is_infinite();
        }
        re = any_inf.select(if INV { V::ZERO } else { V::INFINITY }, re);
    }

    let mut dual = [V::ZERO; N];
    let mut i = 0;
    while i < N {
        let mut dot = V::ZERO;
        for &v in values {
            dot = v.re.mul_adde(v.dual[i], dot);
        }

        dual[i] = if INV {
            (dot * factor * factor * factor).neg()
        } else {
            factor * dot
        };
        i += 1;
    }

    Dual { re, dual }
}

/// `1 / sqrt(d)` for `d = x^2 +- 1`, through `1 / |x|` where the square overflowed.
#[inline(always)]
#[thermite::no_panic]
fn inverse_sqrt_square<V: DualMathVector, P: Policy>(d: V, x: V) -> V {
    let r = d.inverse_sqrt_p::<P>();
    let big = d.is_infinite();
    if thermite::unlikely(big.any()) {
        return big.select(V::ONE / x.abs(), r);
    }
    r
}

/// Whether every component of `v` is zero in every lane. `is_all_zero` reads only the value
/// of a nested dual, so on its own it would call a stationary tangent constant and drop the
/// higher derivatives it carries. Element equality compares every part.
#[inline(always)]
#[thermite::no_panic]
pub(crate) fn all_components_zero<V: FloatVector>(v: V) -> bool {
    if !v.is_all_zero() {
        return false;
    }

    if const { V::IS_COMPOSITE } {
        let mut lane = 0;
        while lane < V::LANES {
            if v.extractv(lane) != <V::Element as Element>::ZERO {
                return false;
            }
            lane += 1;
        }
    }

    true
}

/// `$\ln \sum e^{x_i}$` with the softmax gradient `$\sum w_i x_i'$`,
/// `$w_i = e^{x_i} / \sum e^{x_j}$`.
///
/// The shift by the largest value is taken as a constant. The identity holds for any shift,
/// and a constant one leaves nothing to differentiate where two terms tie for the maximum.
#[inline(always)]
#[thermite::no_panic]
fn logsumexp_softmax<V: DualMathVector, const N: usize, P: Policy>(values: &[Dual<V, N>]) -> Dual<V, N> {
    let Some((&first, rest)) = values.split_first() else {
        return Dual::constant(V::NEG_INFINITY);
    };

    let mut m = first.re;
    for &v in rest {
        m = m.max(v.re);
    }
    let m = V::from_primal(m.to_primal());

    let finite = m.is_finite();
    let mut used = <V::Mask as GenericMask>::FALSY;
    let mut acc = V::ZERO;
    let mut dual = [V::ZERO; N];

    for &v in values {
        let d = v.re - m;
        let e = d.exp_p::<P>();

        // The first term at the maximum is left out of the sum and put back by `ln_1p`. A
        // composite inner vector still has that term's slopes, which are `e - 1`.
        let dominant = d.is_zero().bitandnot(used);
        used |= dominant;
        acc += if const { V::IS_COMPOSITE } {
            dominant.select(d.exp_m1_p::<P>(), e)
        } else {
            e.nz(dominant)
        };

        // An infinite maximum makes every difference NaN. All the weight is on the terms
        // equal to it.
        let w = finite.select(e, V::ONE.zz(v.re.cmp_eq(m)));

        let mut i = 0;
        while i < N {
            dual[i] = w.mul_adde(v.dual[i], dual[i]);
            i += 1;
        }
    }

    let scale = finite.select(V::ONE / (V::ONE + acc), V::ONE);
    let mut i = 0;
    while i < N {
        dual[i] = dual[i] * scale;
        i += 1;
    }

    Dual {
        re: finite.select(m + acc.ln_1p_p::<P>(), m),
        dual,
    }
}


/// The lanes of `x` within `radius` of the origin, or `None` when there are none, so the
/// series below is only paid for when some lane needs it.
#[inline(always)]
#[thermite::no_panic]
fn near_origin<V: FloatVector>(x: V, radius: V) -> Option<V::Mask> {
    let near = x.abs().cmp_le(radius);
    if near.any() { Some(near) } else { None }
}

/// `atanhc'(x) = (1/(1-x^2) - atanhc(x)) / x`, given `v = atanhc(x)`. Both terms tend to 1
/// and differ by `2x^2/3`, so near the origin the series takes over, as in `sinc`. Its terms
/// only fall as `x^2`, hence the smaller radius.
#[inline(always)]
#[thermite::no_panic]
fn atanhc_slope<V: DualMathVector, P: Policy>(x: V, v: V) -> V {
    let d = (V::ONE - x.square()).approx_reciprocal_p::<P>();
    let quotient = (d - v) / x;
    match near_origin(x, <V as FloatVector>::HALF) {
        Some(near) => near.select(atanhc_deriv_series(x), quotient),
        None => quotient,
    }
}

/// `(ln(x/y), x/y, outside)` for the gradients of `rel_entr` and `kl_div`, given
/// `rel = x ln(x/y)`. The log is `-inf` at `x = 0`, and `outside` marks the lanes where both
/// functions are the constant `+inf`.
#[inline(always)]
#[thermite::no_panic]
fn entropy_slopes<V: DualMathVector, P: Policy>(x: V, y: V, rel: V) -> (V, V, V::Mask) {
    let x_zero = x.is_zero();
    let y_zero = y.is_zero();

    let ln_ratio = x_zero.select(V::NEG_INFINITY, rel / x);
    // 0/0 at the corner, where the slope along the y axis is that of x = 0
    let ratio = (x / y).nz(x_zero & y_zero);

    let outside = x.cmp_lt(V::ZERO) | y.cmp_lt(V::ZERO) | y_zero.bitandnot(x_zero);

    (ln_ratio, ratio, outside)
}

/// `sinc'(x)` (or `sinhc'` when `HYPERBOLIC`) as its Taylor series, for `|x| <= 1`.
///
/// The quotient `(cos x - sinc x) / x` subtracts two values that both tend to 1: it reads
/// exactly 0 below `|x|` of about 1e-8 and loses `2 log2(1/x)` bits above that. The series
/// `x sum_{k>=1} c_k x^{2k-2}`, `c_k = (-+1)^k / ((2k-1)! (2k+1))`, has no cancellation and
/// no 0/0, and evaluated in `V`'s own arithmetic a nested dual differentiates it, so every
/// higher derivative at the origin is right too (`sinc''(0) = -1/3`), not the zero a select
/// would substitute. Horner runs on the term ratios `c_k / c_{k-1} = -+1 / ((2k-2)(2k+1))`,
/// small integers exact at every width. Ten terms: the tenth is below `2^-60` at `|x| = 1`.
#[inline(always)]
#[thermite::no_panic]
fn sinc_deriv_series<V: FloatVector, const HYPERBOLIC: bool>(x: V) -> V {
    let sign: thermite::LargeInt = if HYPERBOLIC { 1 } else { -1 };
    let u = x * x;
    let mut acc = V::ONE;
    let mut k: thermite::LargeInt = 10;
    while k >= 2 {
        let r = V::splat(<V::Element as FloatElement>::from_ratio(sign, (2 * k - 2) * (2 * k + 1)));
        acc = (u * r).mul_adde(acc, V::ONE);
        k -= 1;
    }
    x * acc * V::splat(<V::Element as FloatElement>::from_ratio(sign, 3))
}

/// `atanhc'(x) = x sum_{k>=1} (2k / (2k+1)) x^{2k-2}` for `|x| <= 1/2`, for the reasons
/// given at [`sinc_deriv_series`]. The terms fall only as `x^2`: thirty reach `2^-60` at 1/2.
#[inline(always)]
#[thermite::no_panic]
fn atanhc_deriv_series<V: FloatVector>(x: V) -> V {
    let u = x * x;
    let mut acc = V::splat(<V::Element as FloatElement>::from_ratio(60, 61));
    let mut k: thermite::LargeInt = 29;
    while k >= 1 {
        acc = acc.mul_adde(u, V::splat(<V::Element as FloatElement>::from_ratio(2 * k, 2 * k + 1)));
        k -= 1;
    }
    x * acc
}
