#![allow(clippy::needless_arbitrary_self_type)]

//! Mathematical functions for floating-point vector types.
//!
//! Covers core mathematical functions, transcendental functions, spatial computations, and
//! real-valued operations, all written over the vector traits rather than a concrete backend.
//!
//! Precision and performance trade-offs are made through policies. Each mathematical trait
//! has a corresponding version that accepts a policy parameter, which controls the behavior
//! of the functions at the call site.

mod consts;
mod error_norm;
pub mod policy;

pub use consts::FloatConsts;
pub use error_norm::ErrorNorm;

use crate::element::{Element, ElementExt, FloatElement, FloatElementWithBits};
use crate::vector::{FloatVector, FloatVectorWithBits, IntegerVector, NumericVector, RawIntegerVector};

use generic_array::{ArrayLength, GenericArray};

pub mod algorithms;
pub mod base;
pub mod poly;
pub mod specialized;

pub use poly::{PerLane, PolyCoeffs, Primal};

use base::{Base, PowerBase};

pub(crate) mod base_consts;

use policy::{DefaultPolicy, Policy};

pub mod prelude {
    pub use crate::vector::FloatVector;

    pub use super::FloatConsts;
    pub use super::PrimalProjection;
    pub use super::{
        CoreMath, CoreMathWithPolicy, PrimalMath, PrimalMathWithPolicy, RealMath, RealMathWithPolicy, ScalarMath,
        ScalarMathWithPolicy, SpatialMath, SpatialMathWithPolicy, TranscendentalMath, TranscendentalMathWithPolicy,
    };
}

// this is an implementation detail, required to be public so other crates can use it,
// but it's generally not for user-consumption.
#[doc(hidden)]
pub mod scalar;
use scalar::Unwrap;

pub trait Coefficients<T, const N: usize> {
    const COEFFICIENTS: [T; N];
}

pub use crate::vector::PrimalProjection;

/// A float vector whose [`Primal`](PrimalProjection::Primal) carries the full real
/// math suite: every plain float vector and every composite built over one.
///
/// [`PrimalProjection`] itself only promises a [`NumericVector`] primal, so integer
/// vectors can project too. Code that evaluates in `V::Primal` (node tables,
/// quadrature, coefficient generation) bounds on this instead.
///
pub trait PrimalFloatProjection: FloatVector + PrimalProjection<Primal: PrimalMath> {}

/// An integer vector whose [`Primal`](PrimalProjection::Primal) is a plain integer
/// vector. The integer twin of [`PrimalFloatProjection`].
pub trait PrimalIntegerProjection: IntegerVector + PrimalProjection<Primal: RawIntegerVector> {}

impl<V> PrimalFloatProjection for V where V: FloatVector + PrimalProjection<Primal: PrimalMath> {}
impl<V> PrimalIntegerProjection for V where V: IntegerVector + PrimalProjection<Primal: RawIntegerVector> {}

thermite_macros::math_traits! {
    #![thermite(crate)]
    #![scalar(ScalarMath)]
    #![surface]

    /// Float-specific mathematical functions like `ldexp` and `frexp`.
    #[diagnostic::on_unimplemented(
        message = "`{Self}` does not provide float bit-level math (`ldexp`, `frexp`, `flush_denormals`)",
        note = "This trait is auto-implemented for every `FloatVectorWithBits` (concrete float vectors such as `Vector<f32>` / `f32xN`). A bare `f32`/`f64` has to be wrapped in `Vector::<f32>::splat(x)`. For scalar math use `ScalarMath` instead."
    )]
    #[element(FloatElementWithBits)]
    pub trait FloatMath: FloatVectorWithBits {
        /// Computes `self * 2^exp` efficiently.
        ///
        /// The default policy handles the full domain: overflow gives a signed
        /// infinity, underflow a signed zero (or a subnormal under a
        /// `Preserve` denormal policy), and infinities/NaNs pass through. That
        /// costs a handful of compares and selects around the exponent
        /// arithmetic.
        ///
        /// A caller whose exponent is known to stay in range (anything fed by
        /// `frexp`, for instance) can drop all of it with
        /// `ldexp_p::<CheckOverflow<P, false>>(exp)`, leaving an add, a shift
        /// and an or. Out-of-domain inputs are then garbage in, garbage out, and **zero counts
        /// as one**: the exponent lands in an empty field, giving a nonzero value or an infinity.
        fn ldexp(self, exp: Self::SignedBits) -> Self;

        /// Decomposes `self` into its normalized fraction and an integral power of two.
        ///
        /// `self == frac * 2^exp` with `0.5 <= |frac| < 1`; `+-0` gives
        /// `(+-0, 0)`, and infinities and NaNs pass through unchanged. Without
        /// [`check_overflow`](policy::PolicyParameters#without-check_overflow) those give an
        /// unspecified pair, zero included.
        ///
        /// Unless the [`DenormalBehavior`](policy::DenormalBehavior) is set to `Ignore`,
        /// denormal/subnormal values are handled correctly, not flushed. Mixed workloads of
        /// normal and denormal values will be slower than all-similar workloads due to branch
        /// misprediction. This was the fastest approach overall.
        fn frexp(self) -> (Self, Self::SignedBits);

        /// Removes denormal/subnormal values, flushing them to zero.
        ///
        /// At [`Average`](policy::PrecisionPolicy::Average) precision and above, a flushed
        /// value keeps its sign, so `-0.0` and negative denormals give `-0.0`. Below
        /// `Average`, or under [`Crush`](policy::DenormalBehavior::Crush), the sign of a
        /// zero result is not preserved.
        ///
        /// The crate feature `preserve_denormals` will disable this for default policies,
        /// which may be useful when targeting hardware or applications where the processor
        /// will handle denormals automatically.
        ///
        /// See [`DenormalBehavior`](policy::DenormalBehavior) for more options for how to control
        /// this function, as it is used extensively internally.
        fn flush_denormals(self) -> Self;

        /// Floating-point remainder of `self / y`, rounding the quotient toward zero, as C's
        /// `fmod`.
        ///
        /// The result is `self - n * y` for the integer `n = trunc(self / y)`, has the sign
        /// of `self` (including a signed zero) and magnitude below `|y|`. It is always
        /// representable, so where the algorithm applies it is **exact**, bit-identical to
        /// libm.
        ///
        /// - At [`Best`](policy::PrecisionPolicy::Best) and above this holds for every input,
        ///   up to 13 passes for f32 and 42 for f64 in the worst case.
        /// - Below `Best` it holds while `|self / y| < 2^64`: 3 passes for f32, 2 for f64,
        ///   the later ones skipped when no lane needs them. Larger quotients give an
        ///   unspecified value.
        ///
        /// Inputs go through [`flush_denormals`](FloatMath::flush_denormals) first, so under
        /// a flushing policy a subnormal `y` reads as zero and gives NaN.
        ///
        /// `fmod(x, +-inf)` is `x`. An infinite `self`, a zero `y` or a NaN give NaN.
        ///
        /// This is [`rem_quot`](crate::vector::FloatVectorWithBits::rem_quot) with
        /// [`Trunc`](crate::rem::Trunc) rounding. Use that directly for the other rounding
        /// modes, the quotient bits, or a range of your own. The `%` operator is a separate,
        /// cheaper operation that does not make these guarantees.
        fn fmod(self, y: Self) -> Self;

        /// IEEE 754 remainder of `self / y`, rounding the quotient to nearest with ties to
        /// even, as C's `remainder`.
        ///
        /// The result is `self - n * y` for the integer `n` nearest `self / y`, so its
        /// magnitude is at most `|y| / 2` and its sign can differ from `self`'s. A zero
        /// result has the sign of `self`. Like [`fmod`](FloatMath::fmod) it is always
        /// representable and **exact**, bit-identical to libm, under the same precision
        /// tiers (every quotient at `Best` and above, `|self / y| < 2^64` below), the same
        /// denormal flush, and the same special values.
        ///
        /// This is [`rem_quot`](crate::vector::FloatVectorWithBits::rem_quot) with
        /// [`Nearest`](crate::rem::Nearest) rounding. Use that for the quotient bits
        /// (C's `remquo`).
        fn remainder(self, y: Self) -> Self;

        /// Remainder of `self / y` with the quotient rounded per the mode `M`, a marker
        /// from [`crate::rem`]:
        ///
        /// | `M` | quotient | result |
        /// |---|---|---|
        /// | [`Trunc`](crate::rem::Trunc) | toward zero | [`fmod`](FloatMath::fmod), sign of `self` |
        /// | [`Nearest`](crate::rem::Nearest) | nearest, ties to even | [`remainder`](FloatMath::remainder) |
        /// | [`Floor`](crate::rem::Floor) | toward `-inf` | sign of `y`, as Python's `%` |
        /// | [`Euclid`](crate::rem::Euclid) | so the result is `>= 0` | as Rust's `rem_euclid` |
        ///
        /// Precision tiers, denormal flush and special values are those of `fmod`. `Trunc`
        /// and `Nearest` are exact. `Floor` and `Euclid` move a result of the wrong sign by
        /// `|y|`, which is correctly rounded and, like `rem_euclid`, can land on `|y|` itself
        /// when the result is tiny.
        fn modulo<M: crate::rem::RemMode>(self, y: Self) -> Self;

        /// [`modulo`](FloatMath::modulo) together with its quotient, as `(n, r)` with
        /// `self = n * y + r`: Python's `divmod`, with the rounding chosen by `M`.
        ///
        /// `n` has the sign of `self / y` and is exact while `|n| < 2^m` (`2^23` for f32,
        /// `2^52` for f64). Past that it is `n`'s magnitude reduced mod `2^m`, the low bits
        /// `remquo`-style argument reduction needs. It is 0 where `r` is NaN.
        fn divmod<M: crate::rem::RemMode>(self, y: Self) -> (Self::SignedBits, Self);
    }

    /// This is the core set of mathematical operations that form the basis for more advanced functions.
    #[diagnostic::on_unimplemented(
        message = "`{Self}` does not provide core polynomial math (`poly`, `poly_rev`, ...)",
        note = "The math traits are auto-implemented for every float vector (any `FloatVector` whose element is `f32`/`f64`) and for composite float types. A bare `f32`/`f64` does not qualify. Wrap it in `Vector::<f32>::splat(x)`, or use `ScalarMath`'s `scalar_`-prefixed methods."
    )]
    #[element(FloatElement)]
    pub trait CoreMath: FloatVector + PrimalProjection {
        /// Computes the polynomial with the given coefficients at `self`, constant term first.
        ///
        /// The coefficient source decides where the coefficients live (see [`PolyCoeffs`]):
        ///
        /// - `&[E; N]` or `&[E]`: elements, shared by every lane, `x.poly(&[1.0, 2.0, 3.0])`.
        /// - [`PerLane`]`(&[Self; N])` or `PerLane(&[Self])`: one polynomial per lane.
        /// - [`Primal`]`(..)`: constants without their augmented fields, for composites.
        ///
        /// A const-length source unrolls, and on real vectors takes the Estrin lowering below
        /// `Best` precision on ISAs with ILP; a runtime slice keeps the lowering but not the
        /// unrolling. Fused multiply-adds are used where available. The empty polynomial is `0`.
        #[vector_only] #[skip_dispatch] #[compose] fn poly<C: PolyCoeffs<Self>>(self, coeffs: C) -> Self;

        /// [`poly`](CoreMath::poly) with the coefficients in reverse order, leading term first.
        #[vector_only] #[skip_dispatch] #[compose] fn poly_rev<C: PolyCoeffs<Self>>(self, coeffs: C) -> Self;

        /// Computes the ratio of two polynomials at `self`, given the numerator and denominator coefficients.
        ///
        /// Equivalent to `poly(numerator) / poly(denominator)`, but with improved numerical stability in some cases.
        ///
        /// This will use fused multiply-add instructions where available for improved performance and accuracy, but
        /// falls back to standard operations if not.
        #[skip_dispatch] #[compose] fn poly_rational_n<const N: usize, const D: usize>(self, numerator: &[Self::Element; N], denominator: &[Self::Element; D]) -> Self;

        /// Returns the multiplicative inverse of `self`, which is `1 / self`.
        ///
        /// `approx_` because the fast precision tiers take the hardware reciprocal
        /// estimate (refined by one Newton step above `Worst`) where one exists. `Best`
        /// and above, `Preserve` denormal policies, and backends without an estimate all
        /// get the exact `1 / self`.
        ///
        /// If using the policy version, you may select lower precision policies for extra performance,
        /// at the cost of accuracy.
        fn approx_reciprocal(self) -> Self;

        /// Returns the result of dividing `self` by `divisor`, i.e., `self / divisor`.
        ///
        /// Depending on the precision policy and available features, this may be
        /// optimized to use approximate reciprocal and multiplication for better
        /// performance, at the cost of accuracy.
        fn approx_div(self, divisor: Self) -> Self;

        /// Returns `$a/\sqrt{b}$`, spelled `a.approx_div_sqrt(b)`, as one kernel rather
        /// than a divide bolted onto a square root.
        ///
        /// Reach for this wherever a quantity is normalized by a root: a direction
        /// divided by its length, a value divided by a standard deviation, a weight
        /// divided by `$\sqrt{n}$`. Writing `a / b.sqrt()` gets the same answer at the
        /// top precision tier and a strictly worse one everywhere else, because the
        /// separate spelling cannot use the hardware reciprocal-square-root estimate.
        ///
        /// Depending on the precision policy and available features this is either a
        /// multiply by the hardware reciprocal-square-root estimate (refined by one Newton
        /// step above the lowest tier), or an exact square root and divide. At `Best` and
        /// above it is exactly `a / b.sqrt()`, since a hardware divide already returns that
        /// correctly rounded and there is nothing left for the kernel to add.
        ///
        /// `$b = 0$` gives infinity and `$b < 0$` gives NaN, inherited from the root.
        fn approx_div_sqrt(self, denom: Self) -> Self;

        /// `$ab - cd$`, spelled `a.difference_of_products(b, c, d)`, evaluated so the
        /// two products cannot cancel catastrophically.
        ///
        /// Reach for this wherever an expression's correctness argument is "the two
        /// errors cancel by symmetry": cross products and perp-dots, 2x2
        /// determinants and matrix adjugates, discriminants `$b^2 - 4ac$`, the
        /// `$ac - bd$` of a complex multiply, and every sign test built on one of
        /// those.
        ///
        /// Longhand gets this wrong in two ways. Naive `a * b - c * d` loses the
        /// whole difference when the products are close. A _one-sided_ fused
        /// spelling (`a.mul_sube(b, c * d)`) looks like the fix and is worse for the
        /// case that usually matters, because it leaves one product exact and rounds
        /// the other, so `$ab - ba$` comes back as a small non-zero rather than
        /// exactly zero. It does that only on hardware with FMA, which makes it a
        /// portability bug as much as an accuracy one: the same source gives a
        /// self-cross-product of zero on baseline x86 and a denormal on AArch64.
        ///
        /// Four lowerings, chosen at compile time from the FMA capability and the
        /// precision policy:
        ///
        /// | condition | evaluated as | cost |
        /// |---|---|---|
        /// | no true FMA | `a * b - c * d` | 3 ops |
        /// | true FMA, precision below `Average` | `fma(a, b, -cd)` | 2 ops |
        /// | true FMA, precision `Average` | Kahan's compensated form | 4 ops |
        /// | true FMA, precision `Best` or above | the same, with `cd` clamped to the finite range | 6 ops |
        ///
        /// Kahan's form recovers the discarded rounding of `$cd$` with a second FMA
        /// and adds it back, for ~1.5 ulp, correctly signed, and exact whenever the
        /// two products are equal. `Average` is the default policy's tier, so that is
        /// what an unsuffixed call gets. Without FMA the naive form is both the
        /// cheapest available _and_ the only one with the exactness property, so it
        /// runs at every precision rather than emulating a fused multiply.
        ///
        /// **Kahan's form is NaN when `$cd$` overflows or is infinite**, even if `$ab$` is small,
        /// because the recovered rounding is then infinite too. That is what `Average` gives on FMA
        /// hardware. The clamp at `Best` returns the infinity of the correct sign instead, or the
        /// finite difference where neither product reaches twice the largest finite value. It is
        /// still NaN when both products pass that point with the same sign.
        #[skip_dispatch] #[compose] fn difference_of_products(self, b: Self, c: Self, d: Self) -> Self;

        /// `$ab + cd$`, spelled `a.sum_of_products(b, c, d)`.
        ///
        /// The companion to [`difference_of_products`](CoreMath::difference_of_products),
        /// with the same lowerings, overflow behavior and reasoning. A sum of products
        /// cancels exactly as badly as a difference when the two terms have opposite
        /// signs, which is the ordinary case for the imaginary half of a complex
        /// multiply.
        #[skip_dispatch] #[compose] fn sum_of_products(self, b: Self, c: Self, d: Self) -> Self;

        /// The harmonic mean of `N` values, `$N / \sum_i 1/x_i$`.
        ///
        /// The mean that averages *rates*: harmonic over speeds gives the average speed of a
        /// journey, over resistances the value each resistor could be replaced by, over
        /// precision and recall the F1 score. Dominated by the smallest element, which is the
        /// property that makes it the right average for anything that behaves like a
        /// bottleneck.
        ///
        /// Evaluated by scaling every reciprocal by the smallest element before summing, so
        /// the sum lands in `[1, N]` and no term can overflow whatever the spread of the
        /// inputs. Written directly as `$N/\sum 1/x_i$` a single denormal input sends its
        /// reciprocal to infinity and collapses the answer to zero. Scaled, an input range of
        /// `5e-324` to `1e300` is still exact. Below `Average` precision the direct form runs,
        /// with approximate reciprocals, and that failure comes back.
        ///
        /// A zero anywhere in the input gives `0`, which is the limit rather than a special
        /// case. An infinite element simply contributes nothing.
        fn harmonic_mean_n<const N: usize>(values: [Self; N]) -> Self;

        /// [`harmonic_mean_n`](CoreMath::harmonic_mean_n) over a runtime-length slice.
        ///
        /// Same evaluation and same edge cases. The length simply is not a constant, so the
        /// loops cannot unroll and the reduction is serial rather than log-depth. If you know
        /// the count at compile time, prefer
        /// [`harmonic_mean_n`](CoreMath::harmonic_mean_n).
        ///
        /// The mean of no values is `NaN` (`0/0`), matching the empty-average convention
        /// rather than inventing a value.
        #[skip_dispatch] #[compose] fn harmonic_mean(values: &[Self]) -> Self;

        /// `$1 / \sum_i 1/x_i$`, the reciprocal of the sum of reciprocals of `N` values.
        ///
        /// [`harmonic_mean_n`](CoreMath::harmonic_mean_n) without the `N`, and the quantity most
        /// physical "combine these" laws actually want: resistors in parallel, capacitors in
        /// series, spring compliances, the reduced mass `$m_1 m_2/(m_1+m_2)$` of a two-body
        /// problem, thermal contact conductances, and the effective conductivity of a layered
        /// medium. Each of those is this function, **not** the harmonic mean, which is `N`
        /// times larger, a factor that silently multiplies through an entire model if the
        /// two are confused.
        ///
        /// The distinguishing identity: `inv_sum_inv` of `N` copies of `x` is `$x/N$`, while
        /// the harmonic mean of them is `$x$`.
        ///
        /// Same scaled evaluation and same edge cases as
        /// [`harmonic_mean_n`](CoreMath::harmonic_mean_n).
        fn inv_sum_inv_n<const N: usize>(values: [Self; N]) -> Self;

        /// [`inv_sum_inv_n`](CoreMath::inv_sum_inv_n) over a runtime-length slice.
        ///
        /// Same evaluation and same edge cases as
        /// [`harmonic_mean`](CoreMath::harmonic_mean), with the same loss of unrolling. The
        /// empty input gives `$1/0 =$` infinity, the identity of the parallel-combination
        /// law this implements.
        #[skip_dispatch] #[compose] fn inv_sum_inv(values: &[Self]) -> Self;

        /// Returns the inverse square root of `self`, which is `1 / sqrt(self)`.
        ///
        /// If using the policy version, you may select lower precision policies for extra performance,
        /// at the cost of accuracy.
        fn inverse_sqrt(self) -> Self;

        /// Returns `self` raised to the signed integer power of `e`.
        #[skip_dispatch] #[compose] fn powi(self, e: i32) -> Self;

        /// Returns `self` raised to the signed integer power of each element in `e`.
        fn powiv(self, e: Self::Signed) -> Self;
    }

    /// Transcendental mathematical functions like trigonometric, exponential, and logarithmic functions.
    #[diagnostic::on_unimplemented(
        message = "`{Self}` does not provide transcendental math (`sin`, `cos`, `exp`, `ln`, `powf`, ...)",
        label = "no transcendental math",
        note = "This trait is auto-implemented for every float vector (any `FloatVector` whose element is `f32`/`f64`) and for composite float types (`Dual`, `Complex`, `Compensated`). A bare `f32`/`f64` does not qualify. Wrap it in `Vector::<f32>::splat(x)`, or use `ScalarMath`'s `scalar_`-prefixed methods (`x.scalar_exp()`, ...).",
        note = "If `{Self}` already is a `FloatVector` and only the method call fails to resolve, bring the trait into scope: `use thermite::math::TranscendentalMath;`."
    )]
    #[element(FloatElement)]
    pub trait TranscendentalMath: CoreMathWithPolicy {
        /// Trigonometric sine and cosine, together. This will be more efficient than calling `sin` and `cos` separately.
        fn sin_cos(self) -> (Self, Self);
        /// Trigonometric sine
        fn sin(self) -> Self;
        /// Trigonometric cosine
        fn cos(self) -> Self;
        /// Trigonometric tangent
        fn tan(self) -> Self;

        /// Returns `cos(x) - 1` of `self`, which is more precise than `cos(x) - 1` directly near zero.
        ///
        /// Evaluated as `$-2\sin^2(x/2)$`, which has no cancellation near `x = 0`.
        fn cos_m1(self) -> Self;
        /// Returns the versine `$1 - \cos(x)$` of `self`, evaluated as `$2\sin^2(x/2)$` (accurate near zero).
        fn versin(self) -> Self;
        /// Returns the haversine `$\tfrac{1 - \cos(x)}{2}$` of `self`, evaluated as `$\sin^2(x/2)$` (accurate near zero).
        ///
        /// This is the kernel of the haversine great-circle-distance formula.
        fn haversin(self) -> Self;

        /// Sine and cosine of `pi * x`, together. This will be more efficient than calling `sin_pi` and `cos_pi` separately,
        /// and more precise than computing them manually with `sin(pi * x)` and `cos(pi * x)`.
        fn sincos_pi(self) -> (Self, Self);

        /// Trigonometric sine of `pi * x`, with improved precision when the policy allows.
        fn sin_pi(self) -> Self;
        /// Trigonometric cosine of `pi * x`, with improved precision when the policy allows.
        fn cos_pi(self) -> Self;
        /// Trigonometric tangent of `pi * x`, with improved precision when the policy allows.
        fn tan_pi(self) -> Self;

        /// Computes `sin(x) / x` with improved precision when the policy allows.
        ///
        /// `sinc(0)` is `1`, except without [`check_overflow`](policy::PolicyParameters#without-check_overflow),
        /// where it is NaN and has to be guarded by the caller.
        fn sinc(self) -> Self;

        /// Returns `$\frac{1 - \cos(x)}{x^2}$`, finite at `x = 0` where it takes the value `1/2`.
        ///
        /// The denominator is `$x^2$`, not `$x$`: `$\frac{1-\cos x}{x}$` is simply zero at the
        /// origin and has no removable singularity, while this ratio tends to `1/2` and is the one
        /// that appears in practice.
        ///
        /// Written directly, `$1 - \cos x$` has already lost half the mantissa by `x` of order `1e-4`.
        /// Evaluated here as `$\tfrac{1}{2}\,\mathrm{sinc}^2(x/2)$`, an exact identity that needs no series
        /// and no cutoff, and inherits [`sinc`](TranscendentalMath::sinc)'s behaviour at the origin,
        /// NaN without [`check_overflow`](policy::PolicyParameters#without-check_overflow) included.
        ///
        /// This is the second Rodrigues coefficient of the `SO(3)` exponential map, alongside
        /// [`sinc`](TranscendentalMath::sinc) as the first. Rigid-body and Lie-group integrators, IMU
        /// preintegration, and skinning all evaluate it once per timestep. The prevailing practice is a
        /// hand-rolled Taylor cutoff with an arbitrary epsilon.
        fn versinc(self) -> Self;

        /// Computes `$\frac{\sin(\pi x)}{\pi x}$` with improved precision when the policy allows.
        ///
        /// Behaves as [`sinc`](TranscendentalMath::sinc) at `x = 0`.
        fn sinc_pi(self) -> Self;

        /// Hyperbolic sine and cosine, together. This will be more efficient than calling `sinh` and `cosh` separately.
        fn sinh_cosh(self) -> (Self, Self);
        /// Hyperbolic sine
        fn sinh(self) -> Self;
        /// Hyperbolic cosine
        fn cosh(self) -> Self;
        /// Hyperbolic tangent
        ///
        /// Without [`check_overflow`](policy::PolicyParameters#without-check_overflow), magnitudes past
        /// about `1e7` (f32) or `1e16` (f64) give NaN.
        fn tanh(self) -> Self;
        /// Returns the arcsine of `self`. For f32 below `Average` precision, see
        /// [`Medium`](policy::PrecisionPolicy::Medium) on NaN and out-of-domain inputs.
        fn asin(self) -> Self;
        /// Returns the arccosine of `self`. For f32 below `Average` precision, see
        /// [`Medium`](policy::PrecisionPolicy::Medium) on NaN and out-of-domain inputs.
        fn acos(self) -> Self;
        /// Returns the arctangent of `self`. For f32 below `Average` precision, see
        /// [`Medium`](policy::PrecisionPolicy::Medium) on infinite inputs.
        fn atan(self) -> Self;

        /// Inverse hyperbolic sine
        fn asinh(self) -> Self;
        /// Inverse hyperbolic cosine
        fn acosh(self) -> Self;
        /// Inverse hyperbolic tangent
        fn atanh(self) -> Self;
        /// The exponential function, returns `e^(self)`.
        ///
        /// Without [`check_overflow`](policy::PolicyParameters#without-check_overflow), inputs below
        /// about `-1e13` (f32) or `-1e40` (f64), such as a softmax mask of `f32::MIN`, give NaN
        /// rather than `0`. The same goes for `exph`, `exp10` and `exp_m1`.
        fn exp(self) -> Self;
        /// The Half exponential function, returns `0.5 * e^(self)`.
        fn exph(self) -> Self;

        /// `e^self * 2^-SCALE`, the exponential with a power-of-two bias folded into it,
        /// for kernels whose answer is representable when `e^x` is not.
        ///
        /// [`exph`](crate::math::TranscendentalMath::exph) is this at `SCALE = 1`. The shift
        /// costs nothing: the kernel already builds its result as `poly(r) * 2^k`, and
        /// `SCALE` is subtracted from `k` before that scale is formed, so the result is `exp`
        /// times an **exact** power of two rather than an approximation of one. Both ends of
        /// the domain move with it. At `SCALE = 32` the float64 ceiling is 731.96 instead of
        /// 709.78.
        ///
        /// It exists because several functions divide the exponential straight back down,
        /// so forming it whole is the only step that overflows: `sinhc(x)` is `e^x / (2x)`
        /// in the tail, `phi_n(z)` is `e^z / z^n`, and the unscaled `I_nu` is `e^x` times
        /// something below one. Compute the quotient from the scaled exponential, then
        /// scale back with `ldexp`, which is exact.
        ///
        /// # Fallback
        ///
        /// Composite types get a default that forms `e^x` and multiplies afterwards. That is
        /// correct wherever `exp` is, but it has `exp`'s range, which the real implementations
        /// extend. So a composite still fails in the range this function is for, and not
        /// always with an infinity: a double-double forms `inf - inf` for its error term once
        /// the high word overflows, so the fallback can return NaN there. Treat the
        /// fallback's domain as `exp`'s, not this one's.
        fn exp_scaled<const SCALE: i32>(self) -> Self;

        /// The base-2 exponential function, returns `2^(self)`.
        fn exp2(self) -> Self;
        /// The base-10 exponential function, returns `10^(self)`.
        fn exp10(self) -> Self;
        /// Returns `exp(self) - 1` of `self`, which is more precise than calculating `exp(self) - 1` directly.
        fn exp_m1(self) -> Self;
        /// Returns `2^(self) - 1`, which is more precise than calculating `exp2(self) - 1` directly.
        fn exp2_m1(self) -> Self;
        /// Returns `10^(self) - 1`, which is more precise than calculating `exp10(self) - 1` directly.
        fn exp10_m1(self) -> Self;
        /// Returns `$\sqrt{1 + x} - 1$` of `self`, which is more precise than `sqrt(1 + x) - 1` directly near zero.
        ///
        /// Evaluated as `$\frac{x}{\sqrt{1 + x} + 1}$`, which has no cancellation near `x = 0`.
        fn sqrt1pm1(self) -> Self;

        /// Returns `$\sqrt{1 - e^{-x}}$` for `x >= 0`, without the cancellation of the direct form.
        ///
        /// `$1 - e^{-x}$` annihilates for small `x`, so this is evaluated as
        /// `$\sqrt{-\mathrm{expm1}(-x)}$`, which is accurate all the way down. Negative `x` is
        /// outside the domain and gives NaN.
        ///
        /// This is the noise scaling of an exactly-integrated Ornstein-Uhlenbeck step: Langevin and
        /// Bussi-Parrinello thermostats, and the variance-preserving schedules used by diffusion models.
        fn sqrt1mexp(self) -> Self;
        /// Returns `self` raised to the power of `e`.
        ///
        /// Below `Best`, the error grows with `$|e \log_2 x|$`: the logarithm's rounding is
        /// multiplied by the exponent. `f32` at `Average` reaches ~12 ulp for results near
        /// `2^125`. Use a `Best` policy (`powf_p::<Precision>`) where large results must stay
        /// within about one ulp.
        ///
        /// Without [`check_overflow`](policy::PolicyParameters#without-check_overflow), a base of `0`
        /// can give a tiny positive number.
        fn powf(self, e: Self) -> Self;
        /// Returns `$x^e - 1$` where `x = self`, computed accurately as `$e^{e \ln(x)}$`-style `expm1`.
        ///
        /// More precise than `powf(x, e) - 1` when the result is near zero (i.e. `x` near 1 or `e` near 0),
        /// e.g. compound returns/growth rates.
        fn powf_m1(self, e: Self) -> Self;
        /// Returns `$(1 + x)^n$` where `x = self`, computed accurately near `x = 0` as `$e^{n \ln(1 + x)}$`.
        ///
        /// This is the IEEE 754 `compound` operation, and is more precise than `powf(1 + x, n)` for small `x`
        /// (e.g. compound-growth/interest over `n` periods at rate `x`). NaN for `x < -1`, `n = 0`
        /// included.
        fn compound(self, n: Self) -> Self;
        /// Returns `$(1 + x)^n - 1$` where `x = self`, the `$-1$` sibling of
        /// [`compound`](TranscendentalMath::compound).
        ///
        /// Accurate at both ends where the two obvious spellings are not: `compound(x, n) - 1`
        /// cancels when the result is near zero (small `x` or small `n`), and
        /// `powf_m1(1 + x, n)` has already lost `x` entirely by `$|x| < \varepsilon$` because
        /// forming `$1 + x$` rounds it away. Evaluated as `$\mathrm{expm1}(n \ln(1 + x))$`,
        /// which does neither.
        ///
        /// This is the numerator of the shifted Box-Cox transform, and the kernel underneath
        /// `thermite-special`'s `boxcox_1p` and Yeo-Johnson transform, whose whole reason for
        /// existing is data that straddles zero.
        fn compound_m1(self, n: Self) -> Self;
        /// Returns the cube root of `self`.
        fn cbrt(self) -> Self;
        /// Returns the Nth root of `self`.
        ///
        /// This is often faster _and_ more accurate than using `powf(1.0 / N as float)`. Supports
        /// negative numbers for odd N.
        ///
        /// Without [`check_overflow`](policy::PolicyParameters#without-check_overflow), a root of `0`
        /// is NaN for `N` of 5 and up.
        fn nth_root_n<const N: usize>(self) -> Self;
        /// Returns the `n`-th root of `self` for a degree known only at runtime.
        ///
        /// The same arithmetic as [`nth_root_n`](TranscendentalMath::nth_root_n), so the two agree
        /// to the bit at every `n`. The difference is that the special cases (`n` of 1 to 4) are one
        /// uniform branch on the value rather than a compile-time fold. Prefer the const form when
        /// the degree is a literal.
        fn nth_root(self, n: u32) -> Self;
        /// Returns the natural logarithm of `self`.
        ///
        /// # Examples
        ///
        /// Every math function takes a precision policy via its `_p` variant. A quick
        /// sweep against a scalar reference is the cheapest way to validate that a
        /// policy choice is accurate enough for your domain:
        ///
        /// ```
        /// use thermite::prelude::*;
        /// use thermite::math::policy::policies::Precision;
        ///
        /// type V = Vector<f64>;
        ///
        /// let mut max_err = 0.0f64;
        /// for i in 1..=1000 {
        ///     let x = i as f64 * 0.05;
        ///     let y = V::splat(x).ln_p::<Precision>().extract::<0>();
        ///     max_err = max_err.max((y - x.ln()).abs() / x.ln().abs().max(1.0));
        /// }
        /// assert!(max_err < 1e-14, "max relative error {max_err}");
        /// ```
        fn ln(self) -> Self;
        /// Returns `$x \ln y$` with `x = self`, defined as `0` wherever `x` is zero.
        ///
        /// `$0 \cdot \ln 0$` is `$0 \cdot -\infty =$` NaN written directly, and one NaN poisons
        /// every reduction downstream of it: a cross-entropy over a batch with a single
        /// zero-probability term returns NaN for the whole batch. The convention `$x = 0
        /// \Rightarrow 0$` is the limit `$\lim_{x \to 0^+} x \ln y$` and is what information
        /// theory assumes everywhere.
        ///
        /// **A NaN `y` still propagates**, taking priority over the zero guard, matching SciPy
        /// and PyTorch. A negative `y` does not: it is not NaN, so `x = 0` gives `0` there and
        /// only a non-zero `x` yields NaN from the log.
        ///
        /// This is the case where a vector implementation is strictly ahead of a scalar one:
        /// the guard is a masked select costing one instruction, where scalar code needs a
        /// branch per element.
        fn xlogy(self, y: Self) -> Self;

        /// Returns `$x \ln(1 + y)$` with `x = self`, defined as `0` wherever `x` is zero.
        ///
        /// [`xlogy`](TranscendentalMath::xlogy)'s companion for the case where `y` is a small
        /// perturbation, keeping [`ln_1p`](TranscendentalMath::ln_1p)'s accuracy near zero
        /// rather than losing it to `$1 + y$` first. Same zero and NaN conventions.
        fn xlog1py(self, y: Self) -> Self;

        /// Returns `$\sinh(x)/x$` of `self`, the hyperbolic counterpart of [`sinc`](TranscendentalMath::sinc),
        /// with its removable singularity `$\mathrm{sinhc}(0) = 1$` filled in. Without
        /// [`check_overflow`](policy::PolicyParameters#without-check_overflow) it is not, and
        /// `sinhc(0)` is NaN.
        ///
        /// Written directly, `$\sinh(x)/x$` is `$0/0$` at the origin. Small arguments take the
        /// even series `$1 + x^2/6 + x^4/120$` instead, which also skips the `sinh`.
        ///
        /// Unlike `sinc`, this one grows: `$\mathrm{sinhc}(\pm\infty) = +\infty$`, and the naive
        /// spelling gets `$\infty/\infty = $` NaN there rather than the limit.
        ///
        /// Turns up in the hyperbolic exponential map, catenary curves, beam and rod stiffness
        /// matrices in FEM, exact solutions of linear ODE blocks, and the Einstein heat-capacity
        /// function `$x^2 e^x/(e^x-1)^2$`, which is exactly `$1/\mathrm{sinhc}(x/2)^2$`.
        fn sinhc(self) -> Self;

        /// Returns `$\operatorname{atanh}(x)/x$` of `self`, with its removable singularity
        /// `$\mathrm{atanhc}(0) = 1$` filled in. Without
        /// [`check_overflow`](policy::PolicyParameters#without-check_overflow) it is not, and
        /// `atanhc(0)` is NaN.
        ///
        /// The cardinal form of `atanh`, in the same relation to it as
        /// [`sinc`](TranscendentalMath::sinc) is to `sin`. Small arguments take the even series
        /// `$1 + x^2/3 + x^4/5$`, which also skips the `atanh`.
        ///
        /// Defined on `$[-1, 1]$`, even, with `$\mathrm{atanhc}(\pm 1) = +\infty$` and NaN outside.
        ///
        /// This is the shape the *logarithmic mean* actually reduces to, and
        /// [`logmean`](RealMath::logmean) is written on it: with
        /// `$f = \frac{a-b}{a+b}$`,
        ///
        /// ```math
        /// \mathrm{logmean}(a, b) = \frac{a+b}{2\,\mathrm{atanhc}(f)}
        /// ```
        ///
        /// so the `$a \to b$` limit is carried by this function rather than special-cased there.
        /// It is also the inner object of the Ismail-Roe entropy-stable flux, where production
        /// codes write it as an `if` on `$f^2 < 10^{-4}$` that mispredicts across shocks. It also
        /// turns up in relativistic velocity addition, optical-depth ratios in radiative
        /// transfer, and the Legendre function of the second kind `$Q_0$`.
        fn atanhc(self) -> Self;

        /// Returns `$\cosh(x) - 1$` of `self`, the hyperbolic counterpart of
        /// [`cos_m1`](TranscendentalMath::cos_m1).
        ///
        /// Evaluated as `$2\sinh^2(x/2)$`, an exact identity rather than an approximation, so
        /// there is no series and no cutoff, the same treatment shipped `versin` gets from
        /// `$1 - \cos x = 2\sin^2(x/2)$`. The direct spelling instead cancels: `$\cosh x - 1$` is
        /// `$O(x^2)$` against a `$\cosh$` of `$1$`, so it has lost half the mantissa by
        /// `$x \approx 10^{-8}$` and all of it by `$x \approx 10^{-16}$`.
        fn cosh_m1(self) -> Self;

        /// Returns `$\ln(1 + x)$` of `self`.
        fn ln_1p(self) -> Self;
        /// Returns the base-2 logarithm of `self`.
        fn log2(self) -> Self;
        /// Returns the base-10 logarithm of `self`.
        fn log10(self) -> Self;
        /// Returns `$\log_2(1 + x)$` of `self`, which is more precise than `log2(1 + x)` directly near zero.
        fn log2_p1(self) -> Self;
        /// Returns `$\log_{10}(1 + x)$` of `self`, which is more precise than `log10(1 + x)` directly near zero.
        fn log10_p1(self) -> Self;

        /// Returns `$\ln(1 + x) - x$` of `self`, which is accurate near zero where the
        /// subtraction otherwise cancels away every significant digit.
        ///
        /// `$\ln(1+x) \approx x - x^2/2$` for small `x`, so the difference is `$O(x^2)$` while
        /// both terms are `$O(x)$`: computing it as written costs about `$2\varepsilon/|x|$` of
        /// relative error, which is total loss by `$|x| \approx \varepsilon$`. On
        /// `$-1/2 \le x \le 1$` this instead sums the odd series in `$r = x/(2+x)$`,
        ///
        /// ```math
        /// \ln(1+x) - x = r\left(2r^2 \sum_{k \ge 0} \frac{r^{2k}}{2k+3} - x\right)
        /// ```
        ///
        /// which has no cancellation and is exact at `$x = 0$`. Outside that window the
        /// direct form is already accurate to a few ulp and is what runs.
        ///
        /// **The `Medium` and `Worst` policies return the direct form everywhere**, dropping the
        /// series and its window test. That is a change of behavior near zero, not a few ulp:
        /// once `$1 + x$` rounds to `1` the direct form yields `$-x$`, which differs from
        /// `$-x^2/2$` by every digit and by an unbounded factor. Those tiers are the right
        /// choice for arguments that stay clear of zero (where the direct form is a few ulp
        /// anyway, so the series is pure cost) and the wrong one for the near-zero case this
        /// function exists to serve. Ask for `Average` or better there.
        ///
        /// The natural home of `$\ln(1+x)-x$` is a density or deviance: the Poisson/binomial
        /// deviance is `$-k \cdot \mathrm{log1pmx}((\lambda-k)/k)$`, and the same shape turns up
        /// in entropies, Kullback-Leibler divergences and saddle-point approximations.
        fn log1pmx(self) -> Self;

        /// Returns the logarithm of `self` with respect to the given `base`.
        ///
        /// This is simply a convenience method for `self.log2() / base.log2()`.
        fn log(self, base: Self) -> Self;

        /// Returns the logarithm of `self` with respect to the given integer base `N`.
        ///
        /// This is efficient for bases <=32 using a lookup table, and falls back to the general `log(x)/libm::log(N)`
        /// implementation for larger bases.
        ///
        /// For bases 0 and 1, the result is 0 and Infinity respectively.
        fn log_n_n<const N: usize>(self) -> Self;

        /// Returns the logarithm of `self` with respect to an integer base known only at runtime.
        ///
        /// The runtime twin of [`log_n_n`](TranscendentalMath::log_n_n): the same table lookup for
        /// bases up to 32 and the same fallback above, so the two agree to the bit. Bases 0 and 1
        /// give 0 and infinity as there.
        fn log_n(self, n: u32) -> Self;

        /// Returns `$\ln(1 - e^{-x})$`, which depending on the policy may be
        /// an approximation more performant than the exact calculation. If you're using a policy with below
        /// average precision, and happen to have `ln(x)` available, you can use [`ln1m_expnx_ext`](TranscendentalMath::ln1m_expnx_ext) instead
        /// to provide that.
        ///
        /// Those policies also give a wrong value for large `x`, where the answer rounds to zero:
        /// see [`Medium`](policy::PrecisionPolicy::Medium) for f32 and
        /// [`check_overflow`](policy::PolicyParameters#without-check_overflow) for f64.
        fn ln1m_expnx(self) -> Self;

        /// Returns `ln(1 - exp(lnx))`, which depending on the policy may be
        /// an approximation more performant than the exact calculation. If you're using a policy with below
        /// average precision, it's recommended to use this function instead of [`ln1m_expnx`](TranscendentalMath::ln1m_expnx) to provide `ln(x)` directly.
        ///
        /// Although not obvious, `ln(x)` is used internally for the approximation, and if it's already available,
        /// you may as well use this function to avoid recomputing it.
        fn ln1m_expnx_ext(self, lnx: Self) -> Self;
    }

    // TODO: Create an associated type `Scalar` to return for spatial functions,
    // as Complex vectors may want to return real-valued norms/distances.

    /// Spatial mathematical functions like norms and distances.
    ///
    /// These functions are primarily useful in dimensions higher than one.
    #[diagnostic::on_unimplemented(
        message = "`{Self}` does not provide spatial math (`hypot`, `atan2`, ...)",
        note = "This trait is auto-implemented for every float vector (any `FloatVector` whose element is `f32`/`f64`) and for composite float types. A bare `f32`/`f64` does not qualify. Wrap it in `Vector::<f32>::splat(x)`, or use `ScalarMath`'s `scalar_`-prefixed methods."
    )]
    #[element(FloatElement)]
    pub trait SpatialMath: CoreMathWithPolicy {
        /// Computes the Euclidean norm (hypotenuse) of `self` and `other`, i.e., `sqrt(self^2 + other^2)`.
        ///
        /// This is not higher performance than the naive implementation, but is more resistant to overflow and underflow.
        /// If using the worst precision policy, it becomes equivalent to the naive implementation.
        ///
        /// Check out [`hypot_n`](SpatialMath::hypot_n) for N values known at compile time,
        /// and [`hypot_s`](SpatialMath::hypot_s) for a runtime-length slice.
        fn hypot(self, other: Self) -> Self;

        /// Computes the Euclidean norm (hypotenuse) of N values, i.e., `$\sqrt{x_1^2 + x_2^2 + \dots + x_N^2}$`.
        ///
        /// This is typically higher performance than naively computing the sum of squares and then taking the square root,
        /// especially for larger N, and is more resistant to overflow and underflow when using average or higher precision policies.
        ///
        /// `N = 2` is written out as its own arm in every lowering, so
        /// [`hypot`](SpatialMath::hypot) is this function at that length rather than a
        /// separate kernel.
        fn hypot_n<const N: usize>(values: [Self; N]) -> Self;

        /// Computes the inverse Euclidean norm (inverse hypotenuse) of N values, i.e., `$1/\sqrt{x_1^2 + x_2^2 + \dots + x_N^2}$`.
        ///
        /// This is typically higher performance than naively computing the sum of squares, taking the square root, and then inverting,
        /// especially for larger N, and is more resistant to overflow and underflow when using average or higher precision policies.
        ///
        /// At lower precision policies, we can take advantage of fast approximate inverse square root implementations for better performance.
        ///
        /// Check out [`inv_hypot`](SpatialMath::inv_hypot) for two values
        /// and [`inv_hypot_s`](SpatialMath::inv_hypot_s) for a runtime-length slice.
        fn inv_hypot_n<const N: usize>(values: [Self; N]) -> Self;

        /// Computes the inverse Euclidean norm of `self` and `other`, i.e., `1/sqrt(self^2 + other^2)`,
        /// without forming the norm, so it stays representable where the norm overflows.
        ///
        /// [`inv_hypot_n`](SpatialMath::inv_hypot_n) at `N = 2`, as [`hypot`](SpatialMath::hypot)
        /// is [`hypot_n`](SpatialMath::hypot_n).
        fn inv_hypot(self, other: Self) -> Self;

        /// [`hypot_n`](SpatialMath::hypot_n) over a runtime-length slice.
        ///
        /// Same scaling and the same range safety. The length simply is not a constant, so
        /// the two passes cannot unroll and the `N = 1`/`N = 2` shortcuts are runtime
        /// branches. If you know the count at compile time, prefer
        /// [`hypot_n`](SpatialMath::hypot_n).
        ///
        /// The norm of no values is `0`.
        #[skip_dispatch] #[compose] fn hypot_s(values: &[Self]) -> Self;

        /// [`inv_hypot_n`](SpatialMath::inv_hypot_n) over a runtime-length slice.
        ///
        /// Same trade as [`hypot_s`](SpatialMath::hypot_s). The inverse norm of no
        /// values is infinity, matching `1/0`.
        #[skip_dispatch] #[compose] fn inv_hypot_s(values: &[Self]) -> Self;

        /// L1 Norm, or the "Manhattan" distance from the origin.
        ///
        /// For 1D vectors, this is equivalent to the absolute value.
        fn l1_norm(self) -> Self;

        /// L2 Norm, or the "Euclidean" distance from the origin.
        ///
        /// For 1D vectors, this is equivalent to the absolute value.
        fn l2_norm(self) -> Self;

        /// Squared L2 Norm, or the squared "Euclidean" distance from the origin.
        ///
        /// For 1D vectors, this is equivalent to squaring the value.
        fn l2_norm_squared(self) -> Self;
    }

    /// Real-value mathematical functions that cannot be applied to some number types. (e.g., complex numbers)
    #[diagnostic::on_unimplemented(
        message = "`{Self}` does not provide real-valued math (`to_degrees`, `to_radians`, `tolerance`, ...)",
        note = "`RealMath` builds on both `TranscendentalMath` and `SpatialMath`, and is only meaningful for real-valued float vectors. Number types like `Complex` deliberately do not implement it. A bare `f32`/`f64` does not qualify either. Wrap it in `Vector::<f32>::splat(x)`, or use `ScalarMath`."
    )]
    #[element(FloatElement)]
    pub trait RealMath: TranscendentalMathWithPolicy + SpatialMathWithPolicy {
        /// Returns the precision tolerance based on the selected policy. This is a good
        /// default tolerance to use for numerical methods.
        #[skip_dispatch] #[compose] fn tolerance() -> Self;

        /// Converts angles from radians to degrees.
        fn to_degrees(self) -> Self;

        /// Converts angles from degrees to radians.
        fn to_radians(self) -> Self;

        /// Wraps the angle (radians) in `self` to the range `[-π, π)`.
        ///
        /// The formula for this is `self - floor((self + π) / 2π) * 2π`
        fn wrap_angle(self) -> Self;

        /// Computes the smallest difference between two angles (in radians),
        /// taking into account angle wrapping.
        ///
        /// To get the "distance" between two angles, use the absolute value of the result.
        fn angle_diff(self, other: Self) -> Self;

        /// Returns the four-quadrant arctangent of `self` and `x`.
        ///
        /// This method is only defined for real-valued types.
        fn atan2(self, x: Self) -> Self;

        /// Linearly interpolates between `a` and `b` based on the value of `self`.
        ///
        /// This operation is not clamped.
        fn lerp(self, a: Self, b: Self) -> Self;

        /// Scales `self` from the input range `[in_min, in_max]` to the output range `[out_min, out_max]`.
        ///
        /// This operation is not clamped.
        fn rescale(self, in_min: Self, in_max: Self, out_min: Self, out_max: Self) -> Self;

        /// Returns `$\ln(e^{a} + e^{b})$` computed in a numerically stable way that avoids overflow,
        /// where `a = self` and `b = other`.
        ///
        /// Evaluated as `$\max(a, b) + \ln(1 + e^{-|a - b|})$`, so the result is accurate even when `a`
        /// and `b` are large. This is the workhorse of stable log-domain probability arithmetic
        /// (e.g. the two-argument log-sum-exp).
        ///
        /// Without [`check_overflow`](policy::PolicyParameters#without-check_overflow), arguments more
        /// than about `1e13` (f32) or `1e40` (f64) apart, such as a mask of `f32::MIN`, give a
        /// result too low by about 88 (f32) or 710 (f64).
        fn logaddexp(self, other: Self) -> Self;

        /// The logarithmic mean `$L(x, y) = \frac{x - y}{\ln x - \ln y}$`, for positive `x` and `y`.
        ///
        /// Sits between the geometric and arithmetic means, and is the mean that arises whenever a
        /// quantity varies exponentially across an interval, the log-mean temperature difference of a
        /// heat exchanger being the standard example.
        ///
        /// The defining form cancels in _both_ the numerator and the denominator as `x` approaches `y`,
        /// which is the common case rather than a corner. Evaluated here as
        /// `$\frac{x - y}{2\,\mathrm{atanh}\!\left(\frac{x-y}{x+y}\right)}$`, which is stable
        /// throughout. For nearby arguments the subtraction is exact by Sterbenz's lemma and `atanh`
        /// is accurate near zero. Equal arguments return `x`, the limiting value. Arguments more
        /// than a factor of 3 apart use the defining form, which no longer cancels there while
        /// `atanh` does lose accuracy.
        ///
        /// Without [`check_overflow`](policy::PolicyParameters#without-check_overflow), equal
        /// arguments give NaN.
        fn logmean(self, other: Self) -> Self;

        /// Returns `$\ln\left(\sum_{i} e^{x_i}\right)$` over `N` values, computed in a
        /// numerically stable way that avoids overflow.
        ///
        /// The N-ary [`logaddexp`](RealMath::logaddexp): normalizing a set of log-weights,
        /// the denominator of a log-softmax, the forward pass of an HMM. The largest term is
        /// factored out first, so no intermediate exponential can overflow whatever the
        /// inputs are.
        ///
        /// `N = 0` gives `-inf`, the empty sum and the identity of `logaddexp`, so folding
        /// this over any partition of the inputs agrees with running it over all of them at
        /// once. Above the `Worst` precision policy the non-dominant terms go through
        /// `ln_1p`, which keeps the answer accurate when one weight dominates.
        ///
        /// The fast policies share [`logaddexp`](RealMath::logaddexp)'s limit on how far apart the
        /// values may be.
        ///
        /// # Examples
        ///
        /// ```
        /// use thermite::prelude::*;
        ///
        /// type V = Vector<f64>;
        ///
        /// // Overflows outright if evaluated as `ln(e^1000 + e^1001 + e^999)`.
        /// let y = V::logsumexp_n([V::splat(1000.0), V::splat(1001.0), V::splat(999.0)]);
        /// assert!((y.extract::<0>() - 1001.4076059644443).abs() < 1e-12);
        /// ```
        fn logsumexp_n<const N: usize>(values: [Self; N]) -> Self;

        /// [`logsumexp_n`](RealMath::logsumexp_n) over a runtime-length slice.
        ///
        /// Same shifted evaluation and the same overflow safety. The length simply is not a
        /// constant, so the max and the sum are serial folds rather than tree reductions and
        /// the `N = 1`/`N = 2` shortcuts are runtime branches. If you know the count at
        /// compile time, prefer [`logsumexp_n`](RealMath::logsumexp_n).
        ///
        /// The empty input gives `-inf`, the identity of `logaddexp`, so folding this over
        /// any partition of the inputs agrees.
        #[skip_dispatch] #[compose] fn logsumexp(values: &[Self]) -> Self;

        /// Returns `$\ln(e^{a} - e^{b})$` where `a = self` and `b = other`, computed in a
        /// numerically stable way that avoids overflow.
        ///
        /// The subtractive counterpart of [`logaddexp`](RealMath::logaddexp), for removing a
        /// term from a log-domain sum (a leave-one-out normalizer, a difference of
        /// cumulative distribution functions in log space). Evaluated as
        /// `$a + \ln(1 - e^{-(a - b)})$` via [`ln1m_expnx`](TranscendentalMath::ln1m_expnx),
        /// so no intermediate exponential overflows and the precision ladder is that
        /// kernel's.
        ///
        /// At `Average` precision and above, `$\ln(1 - e^{-x})$` is split into two regimes
        /// at `$\ln 2$`, keeping the subtraction inside `exp_m1` below the split and inside
        /// `ln_1p` above it, which is accurate at both ends of the gap. A single
        /// `$(1 - e^{-x})$` followed by a log loses the small gaps to cancellation and the
        /// large ones to `$1 - e^{-x}$` rounding to exactly 1. Below `Average`,
        /// `ln1m_expnx`'s cheaper forms apply, with the accuracy losses those tiers accept and
        /// its limit on large gaps `a - b`.
        ///
        /// The result exists only for `a >= b`, and is `-inf` at `a == b`. An `a < b` input
        /// is out of domain and gives NaN at `Average` precision and above.
        fn logsubexp(self, other: Self) -> Self;

        /// The entropy term `$-x \ln x$` of `self`, extended to the closed half-line.
        ///
        /// ```math
        /// \mathrm{entr}(x) = \begin{cases} -x \ln x & x > 0 \\ 0 & x = 0 \\ -\infty & x < 0\end{cases}
        /// ```
        ///
        /// The `$x = 0$` value is the limit. The `$-\infty$` below zero is not a limit but a
        /// convention, the extended-value form that keeps `entr` concave over all of `$\mathbb{R}$`
        /// so a convex solver can use it as a barrier. SciPy, CVXPY and Convex.jl all define it
        /// this way. Summing `entr` over a distribution gives its Shannon entropy in nats.
        fn entr(self) -> Self;

        /// The relative-entropy term `$x \ln(x/y)$`, with `x = self`.
        ///
        /// ```math
        /// \mathrm{rel\_entr}(x, y) = \begin{cases} x \ln(x/y) & x > 0,\; y > 0 \\ 0 & x = 0,\; y \ge 0 \\ +\infty & \text{otherwise}\end{cases}
        /// ```
        ///
        /// **This is the Kullback-Leibler summand**: `$D_{KL}(P \Vert Q)$` is the sum of
        /// `rel_entr` over the two distributions, and [`kl_div`](RealMath::kl_div) is the one
        /// that carries extra terms, not this. The naming is
        /// SciPy's and catches people out in both directions.
        ///
        /// The `$+\infty$` covers `$y = 0$` at positive `x` (an event the model assigns zero
        /// probability but the data observed, which is an infinite surprise) as well as
        /// negative inputs, which are out of domain.
        fn rel_entr(self, y: Self) -> Self;

        /// The convex-programming Kullback-Leibler divergence term, with `x = self`.
        ///
        /// ```math
        /// \mathrm{kl\_div}(x, y) = \begin{cases} x \ln(x/y) - x + y & x > 0,\; y > 0 \\ y & x = 0,\; y \ge 0 \\ +\infty & \text{otherwise}\end{cases}
        /// ```
        ///
        /// The `$-x + y$` tail is **not** part of the Kullback-Leibler divergence. It is what
        /// makes this the Bregman divergence generated by `$x \ln x$`, which is non-negative and
        /// zero only at `$x = y$` even when the arguments are unnormalized, the property a
        /// solver needs and that the bare summand lacks. For the divergence itself use
        /// [`rel_entr`](RealMath::rel_entr), whose sum over a *normalized* pair equals this
        /// one's because the tails cancel.
        ///
        /// That tail is also why the formula cannot be evaluated as written. With
        /// `$y = x(1+u)$` the log term is `$-xu + xu^2/2$` and the tail is `$+xu$`: two
        /// first-order quantities cancelling to a second-order answer, so near `$x = y$` the
        /// direct form has **no correct digits**. Evaluated here as the identity
        /// `$-x \cdot \mathrm{log1pmx}((y-x)/x)$`, which moves the cancellation inside
        /// [`log1pmx`](TranscendentalMath::log1pmx), which is built to absorb it. Same identity
        /// as the Poisson deviance: `bd0` in `thermite-special` is this function under another
        /// name.
        fn kl_div(self, y: Self) -> Self;

        /// Generalized smoothstep function of Order `2N-1`. Note: The "smoothness"
        /// for higher order is in terms of the number of continuous derivatives,
        /// not in terms of visual smoothness, though they are related in some ways.
        ///
        /// For N=0, this is equivalent to the step function. \
        /// For N=1, this is a linear line between 0 and 1. \
        /// For N=2, this is equivalent to the standard 3rd-order smoothstep function. \
        /// For N=3, this is equivalent to the 5th-order "smootherstep" function.
        ///
        /// For single precision, N can go up to 10, whereas for double precision, N can go up to 20.
        /// An order whose integer coefficients the element type cannot hold exactly fails
        /// to compile.
        ///
        /// See [`smooth_interpolator`](RealMath::smooth_interpolator) for a more advanced interpolator with
        /// infinite differentiability.
        ///
        /// # Examples
        ///
        /// ```
        /// use thermite::prelude::*;
        ///
        /// type V = Vector<f64>;
        ///
        /// // Standard 3rd-order smoothstep (N = 2) over the default [0, 1] edges:
        /// // 3t^2 - 2t^3
        /// let y = V::splat(0.25).smoothstep::<2>(None);
        /// assert!((y.extract::<0>() - 0.15625).abs() < 1e-15);
        /// ```
        ///
        /// Order 20 is past single precision:
        ///
        /// ```compile_fail
        /// use thermite::prelude::*;
        ///
        /// let y = Vector::<f32>::splat(0.25).smoothstep::<20>(None);
        /// ```
        fn smoothstep<const N: usize>(self, edges: Option<(Self, Self)>) -> Self;

        /// The order-`N` [`smoothstep`](RealMath::smoothstep) centered on its midpoint,
        /// `$S_N(\tfrac12 + x) - \tfrac12$` for `x` in `[-1/2, 1/2]`: odd in `x`, from `-1/2` to
        /// `1/2`.
        ///
        /// Evaluated directly rather than as `smoothstep(x + 1/2) - 1/2`, which cancels near
        /// `x = 0` and loses the relative accuracy of small results. With `z = 1/4 - x^2` it is
        /// `x P(z)`, `P` of degree `N - 1` whose coefficients are odd integers times powers of
        /// two, exact once `N` is known: `z` and `N` multiply-adds, and a few ulp through
        /// `N = 20`. The same orders as `smoothstep` are supported. Outside `[-1/2, 1/2]` it
        /// follows the polynomial.
        ///
        /// # Examples
        ///
        /// ```
        /// use thermite::prelude::*;
        ///
        /// type V = Vector<f64>;
        ///
        /// // N = 2: S(1/2 + x) - 1/2 = 3x/2 - 2x^3.
        /// let y = V::splat(0.25).smoothstep_centered::<2>();
        /// assert!((y.extract::<0>() - 0.34375).abs() < 1e-15);
        /// ```
        fn smoothstep_centered<const N: usize>(self) -> Self;

        /// Returns the inverse smoothstep of `self`, which is the value that would produce `self` when passed to `smoothstep`.
        ///
        /// N from 0..=2 have fast closed-form solutions, while higher N use numerical root-finding methods, which will inherently
        /// be much slower.
        ///
        /// # Examples
        ///
        /// Round-trips [`smoothstep`](RealMath::smoothstep), even at high orders where
        /// the inverse must be found numerically:
        ///
        /// ```
        /// use thermite::prelude::*;
        ///
        /// type V = Vector<f64>;
        ///
        /// let x = V::splat(1.0 / 16.0);
        /// let y = x.smoothstep::<12>(None);
        /// let x_back = y.inverse_smoothstep::<12>(None);
        /// assert!((x_back.extract::<0>() - x.extract::<0>()).abs() < 1e-9);
        /// ```
        fn inverse_smoothstep<const N: usize>(self, edges: Option<(Self, Self)>) -> Self;

        /// Derivative of the [`smoothstep`](RealMath::smoothstep) function of order `2N-1`, at the given point.
        fn smoothstep_derivative<const N: usize>(self, edges: Option<(Self, Self)>) -> Self;

        /// C∞-smooth interpolation factor between the given edges (defaulting to 0 and 1).
        ///
        /// Constructs a smooth transition function using:
        ///
        /// ```text
        /// f(x) = e^(-1 / (k * x))
        /// g(x) = f(x) / (f(x) + f(1 - x))
        /// ```
        ///
        /// The result is C∞-differentiable (infinitely smooth), with all derivatives vanishing
        /// at both endpoints, so it beats polynomial smoothstep wherever flatness at the edges
        /// is what matters.
        ///
        /// The `k` parameter controls the shape of the transition:
        /// - `k < 1`: sharpens the curve, concentrating the transition near the midpoint.
        /// - `k = 1`: the standard balanced sigmoid-like transition.
        /// - `k > 1`: stretches the transition region, so the curve is more gradual.
        /// - `$k \approx 2/\sqrt{3}$` (~1.1547): the function becomes bimodal. Use with caution above this value.
        fn smooth_interpolator(self, edges: Option<(Self, Self)>, k: Self) -> Self;

        /// Inverse of [`smooth_interpolator`](crate::math::RealMath::smooth_interpolator).
        ///
        /// Given an output value `y` in `[0, 1]`, recovers the input `x` such that
        /// `smooth_interpolator(x, edges, k) ≈ y`.
        fn smooth_interpolator_inverse(self, edges: Option<(Self, Self)>, k: Self) -> Self;

        /// Returns 1 if `self` is greater than or equal to `edge`, otherwise returns 0.
        fn step(self, edge: Self) -> Self;
    }

    /// **Experimental.** Designs that are not settled yet, kept out of the shipped traits so
    /// they can move without a breaking change.
    ///
    /// Nothing here is stable: methods may change signature, be renamed, or be deleted. When a
    /// design settles it graduates into the trait it belongs in and the entry here goes away.
    #[element(FloatElement)]
    pub trait ExperimentalMath: CoreMathWithPolicy {
        /// **Experimental.** `base^self * 2^-SCALE`, or `(base^self - 1) * 2^-SCALE` if `M1`.
        ///
        /// One entry point for the whole exponential family. `B` picks the base (see
        /// [`base`]). `SCALE` and `M1` work the same for every base, so
        /// they are const parameters instead of more types.
        ///
        /// | shipped spelling | here |
        /// |---|---|
        /// | `exp(x)` | `exponential::<BaseE, 0, false>` |
        /// | `exp_m1(x)` | `exponential::<BaseE, 0, true>` |
        /// | `exph(x)` | `exponential::<BaseE, 1, false>` |
        /// | `exp_scaled::<S>(x)` | `exponential::<BaseE, S, false>` |
        /// | `exp2(x)` | `exponential::<Base2, 0, false>` |
        /// | `exp10_m1(x)` | `exponential::<Base10, 0, true>` |
        /// | *(does not exist)* | `exponential::<Base2, S, false>` |
        ///
        /// The last row has no shipped equivalent. `2^x` overflows at `x = 1024`, while
        /// `exponential::<Base2, S, false>` stays finite up to `x = 1024 + S`.
        ///
        /// With `M1` the scale applies to the difference, `(base^x - 1) * 2^-SCALE`, which is
        /// what `phi_n(z) = expm1(z)/z^n` wants past `expm1`'s own overflow at 709.78.
        fn exponential<B: Base<Self::Element>, const SCALE: i32, const M1: bool>(self) -> Self;

        /// **Experimental.** `base^y * 2^-shift`, or `(base^y - 1) * 2^-shift` if `M1`, where the base is
        /// `self` ([`Dynamic`](crate::math::base::Dynamic)), `1 + self`
        /// ([`OnePlus`](crate::math::base::OnePlus)), or a constant
        /// ([`Fixed<B>`](crate::math::base::Fixed)).
        ///
        /// The whole power family as one kernel: `x^y = 2^(y log2 x)`, the integer part of
        /// the exponent extracted once, the fraction through one polynomial. The three
        /// modifiers act on that:
        ///
        /// | shipped spelling | here |
        /// |---|---|
        /// | `powf(x, y)` | `power::<Dynamic, false>(x, y, 0)` |
        /// | `powf_m1(x, y)` | `power::<Dynamic, true>(x, y, 0)` |
        /// | `compound(x, n)` | `power::<OnePlus, false>(x, n, 0)` |
        /// | `compound_m1(x, n)` | `power::<OnePlus, true>(x, n, 0)` |
        /// | `exp(x)` | `power::<Fixed<BaseE>, false>(_, x, 0)` |
        /// | *(does not exist)* | `power::<Dynamic, false>(x, y, k)`: `x^y / 2^k` without forming `x^y` |
        ///
        /// `shift` is integer-valued and per lane: it is subtracted from the result's
        /// exponent before the exponent field is written, so `x^y * 2^-shift` is exact
        /// where `x^y` alone would have overflowed or underflowed. `M1` takes the small
        /// answer straight from the polynomial where `y log2(base)` rounds to zero, so it
        /// never cancels. With a shift it is the scaled difference, `(x^y - 1) * 2^-shift`,
        /// the form `exp_m1` past its overflow wants (`e^x - 1` is `e^x` there).
        ///
        /// The `exp` family is this over a fixed base: `exp(x)` is
        /// `power::<Fixed<BaseE>, false>(_, x, 0)`, `exph` the same with `shift = 1`,
        /// `exp_scaled::<S>` with `shift = S`, `exp2`/`exp10` over `Base2`/`Base10`, and
        /// the `_m1` forms with `M1`. The base decides the unit of its reduced fraction
        /// ([`BaseKind::NATURAL`](crate::math::base::BaseKind::NATURAL)), and the kernel evaluates
        /// the matching series.
        ///
        /// On a real vector type the base kinds carry their extra precision inside the
        /// kernel (`1 + x` as two words for `OnePlus`, the two-word log core for
        /// `Dynamic`). A composite takes the kinds' one-word reductions.
        fn power<K: PowerBase<Self::Element>, const M1: bool>(self, y: Self, shift: Self) -> Self;

        /// The logarithm to the base `K` names: the inverse of
        /// [`power`](crate::math::ExperimentalMath::power).
        ///
        /// `self` is the operand the kind reads its base from, exactly as for `power`
        /// (ignored by a fixed base), `y` the argument. `M1` takes `log_base(1 + y)`
        /// without forming `1 + y`.
        ///
        /// | function | as `logarithm` |
        /// |---|---|
        /// | `log(y, x)` | `logarithm::<Dynamic, false>(x, y)` |
        /// | `log_{1+x}(y)` | `logarithm::<OnePlus, false>(x, y)` |
        /// | `log2(y)` / `log10(y)` / `ln(y)` | `logarithm::<Fixed<Base2 / Base10 / BaseE>, false>(_, y)` |
        /// | `log2(1 + y)`, `ln_1p(y)` | the same with `M1` |
        ///
        /// On f32/f64 the integer part of `log2 y` is exact, so `log2(2^k) == k` for every
        /// `k` (the `ln(y) * log2(e)` spelling misses a sixth of them), and the fixed
        /// bases multiply by a two-part constant.
        fn logarithm<K: PowerBase<Self::Element>, const M1: bool>(self, y: Self) -> Self;
    }

    /// "Primal" math for _single-value_ real numbers: plain float vectors and
    /// `Compensated`, but never derivative- or component-carrying composites like
    /// `Dual` or `Complex`. Effectively a stricter form of real-valued math.
    ///
    /// A primal type is its own [`Primal`](PrimalProjection::Primal), which makes
    /// it the storage type for precomputed constants and coefficient tables shared
    /// with the composites built over it.
    #[diagnostic::on_unimplemented(
        message = "`{Self}` is not a primal (single-value real) float vector",
        note = "`PrimalMath` is implemented for plain real float vectors and `Compensated`, never for derivative- or component-carrying composites such as `Dual` or `Complex`.",
        note = "For a composite type, use its associated `Primal` type (`Self::Primal` via `PrimalProjection`) instead of the composite itself."
    )]
    #[element(FloatElement)]
    pub trait PrimalMath: RealMathWithPolicy + PrimalProjection<Primal = Self> {
    }

    scalar_extras {
        /// Square root of `self`.
        ///
        /// Unlike the rest of this trait, `sqrt` is exact (correctly rounded) on all supported
        /// formats rather than a policy-driven approximation, so the policy is ignored. This
        /// exists only so scalar code can spell it the same way as the other `scalar_` methods.
        /// On vectors, `sqrt` is an inherent [`FloatVector`] method rather than a math trait one.
        #[inline(always)]
        fn scalar_sqrt_p<P: Policy>(self) -> Self {
            FloatElement::sqrt(self)
        }

        /// Square root of `self`.
        ///
        /// See [`ScalarMathWithPolicy::scalar_sqrt_p`]. `sqrt` is exact, so this is the scalar
        /// spelling of the inherent [`FloatVector::sqrt`] vector method.
        #[inline(always)]
        fn scalar_sqrt(self) -> Self {
            ScalarMathWithPolicy::scalar_sqrt_p::<DefaultPolicy>(self)
        }

        /// Scalar form of [`CoreMathWithPolicy::poly_p`], over the width-1 `Vector<Self>`.
        ///
        /// Written by hand because the coefficient source is bounded on the vector type,
        /// which the generated scalar forms cannot spell.
        #[inline(always)]
        fn scalar_poly_p<P: Policy, C: PolyCoeffs<crate::Vector<Self>>>(self, coeffs: C) -> Self
        where
            Self: crate::register::FloatRegister<Storage = Self>,
            crate::Vector<Self>: CoreMathWithPolicy,
        {
            crate::Vector::<Self>(self).poly_p::<P, C>(coeffs).0
        }

        /// Scalar form of [`CoreMathWithPolicy::poly_rev_p`]. See [`ScalarMathWithPolicy::scalar_poly_p`].
        #[inline(always)]
        fn scalar_poly_rev_p<P: Policy, C: PolyCoeffs<crate::Vector<Self>>>(self, coeffs: C) -> Self
        where
            Self: crate::register::FloatRegister<Storage = Self>,
            crate::Vector<Self>: CoreMathWithPolicy,
        {
            crate::Vector::<Self>(self).poly_rev_p::<P, C>(coeffs).0
        }

        /// Scalar form of [`CoreMath::poly`]. See [`ScalarMathWithPolicy::scalar_poly_p`].
        #[inline(always)]
        fn scalar_poly<C: PolyCoeffs<crate::Vector<Self>>>(self, coeffs: C) -> Self
        where
            Self: crate::register::FloatRegister<Storage = Self>,
            crate::Vector<Self>: CoreMathWithPolicy,
        {
            ScalarMathWithPolicy::scalar_poly_p::<DefaultPolicy, C>(self, coeffs)
        }

        /// Scalar form of [`CoreMath::poly_rev`]. See [`ScalarMathWithPolicy::scalar_poly_p`].
        #[inline(always)]
        fn scalar_poly_rev<C: PolyCoeffs<crate::Vector<Self>>>(self, coeffs: C) -> Self
        where
            Self: crate::register::FloatRegister<Storage = Self>,
            crate::Vector<Self>: CoreMathWithPolicy,
        {
            ScalarMathWithPolicy::scalar_poly_rev_p::<DefaultPolicy, C>(self, coeffs)
        }
    }
}
// #[macro_export]
// macro_rules! poly {
//     ()
// }

// Helper macro to declare math traits and implementations
// for both policy and default policy versions. This reduces
// boilerplate and ensures consistency between the two traits,

#[cfg(test)]
mod tests {
    use super::ScalarMath;

    #[test]
    fn test_f32_scalar_math() {
        let x: f32 = 1.0;
        let _ = x.scalar_sin();

        assert_eq!(4.0f32.scalar_sqrt(), 2.0);
        assert_eq!(4.0f64.scalar_sqrt(), 2.0);
    }
}
