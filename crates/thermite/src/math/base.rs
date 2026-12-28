//! Bases for exponentials, powers and logarithms, chosen at compile time.
//!
//! Every type here is a marker passed as a type parameter to
//! [`ExperimentalMath::exponential`](super::ExperimentalMath::exponential),
//! [`power`](super::ExperimentalMath::power) or
//! [`logarithm`](super::ExperimentalMath::logarithm). Which base to use is resolved at
//! compile time, so the choice costs no branch.
//!
//! # Constant bases
//!
//! These implement [`Base`], the bound `exponential` takes.
//!
//! | Type | Base | Shipped equivalent |
//! |---|---|---|
//! | [`BaseE`] | `e` | `exp`, `ln` |
//! | [`Base2`] | 2 | `exp2`, `log2` |
//! | [`Base10`] | 10 | `exp10`, `log10` |
//! | [`Const<N>`](Const) | any integer `N` in `2..=32` | none |
//!
//! `exponential::<B, SCALE, M1>` computes `base^x * 2^-SCALE`, or `(base^x - 1) * 2^-SCALE`
//! when `M1` is true:
//!
//! ```text
//! x.exponential::<Base2, 0, false>()    2^x
//! x.exponential::<BaseE, 0, true>()     e^x - 1
//! x.exponential::<Base2, 10, false>()   2^x * 2^-10
//! x.exponential::<BaseE, 8, true>()     (e^x - 1) * 2^-8
//! ```
//!
//! The scale is subtracted from the result's exponent field rather than applied as a
//! multiply, so the last line stays finite up to `x = 1034`, where plain `2^x` overflows at
//! 1024.
//!
//! # Power kinds
//!
//! `power` and `logarithm` take a [`PowerBase`], which says where the base comes from. It is
//! either the operand itself, one plus the operand, or one of the constant bases above.
//!
//! | Type | Base | `x.power::<K, false>(y, shift)` | `x.logarithm::<K, false>(y)` |
//! |---|---|---|---|
//! | [`Dynamic`] | `x` | `x^y * 2^-shift` (`powf`) | `log_x(y)` |
//! | [`OnePlus`] | `1 + x` | `(1 + x)^y * 2^-shift` (`compound`) | `log_{1+x}(y)` |
//! | [`Fixed<B>`](Fixed) | `B` | `B^y * 2^-shift` (`exp` for `BaseE`) | `log_B(y)` |
//!
//! `Fixed<B>` ignores `x` entirely. `OnePlus` forms `1 + x` in two words, so a small `x`
//! keeps the low bits that `powf(1 + x, y)` would round away. Below `x = -1` it returns NaN,
//! the same as IEEE 754 `compound`.
//!
//! # Element types
//!
//! Both traits take the element as a parameter (`Base<f64>`, `PowerBase<f32>`), so each
//! element supplies its own constants and reduction. This module implements them for `f32`
//! and `f64`. `thermite-dual` and `thermite-complex` implement them for
//! `Dual<E, N>` and `Complex<E>`, which is how those types get `power` and `exponential` on
//! the same kernels.
//!
//! # Implementing a base
//!
//! A `Base<E>` provides three things:
//!
//! - [`LOG_FACTOR`](Base::LOG_FACTOR), which is `log_base(e)`. Every domain bound derives
//!   from it, since `log_base(x) = ln(x) * LOG_FACTOR`. For example, `f64` overflows `e^x`
//!   at `x = 709.78`, and `709.78 * log2(e) = 1023.996` is where `2^x` overflows.
//! - [`FAST_MAX_EXP`](Base::FAST_MAX_EXP), the overflow ceiling the fast policy tiers use.
//!   This one is set by hand rather than derived (see its docs).
//! - [`reduce`](Base::reduce), which splits `x` into `(k, r, r_lo)` with
//!   `base^x = 2^k e^(r + r_lo)`, `k` integer-valued and `r_lo` an optional low word
//!   (`-0.0` when the reduction has none).
//!
//! [`BaseKind::NATURAL`] and [`from_log`](Base::from_log) have defaults. Override `NATURAL`
//! when `r` is exact in log2 units and converting it to natural units would round it, which
//! is the case for base 2.
//!
//! # Limitations
//!
//! Everything here is experimental. The generic entry points are reachable only through
//! [`ExperimentalMath`](super::ExperimentalMath), and the traits, markers and signatures may
//! change or disappear before they settle. `Const<N>` outside `2..=32` fails to compile.

use crate::math::FloatConsts;
use crate::math::policy::{Policy, PrecisionPolicy};
use crate::math::specialized::SpecializedTranscendentalMath;
use crate::prelude::*;

/// Which of the three things [`power`](crate::math::ExperimentalMath::power)'s operand is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PowerBaseKind {
    /// The operand is the base: `x^y`.
    Dynamic,
    /// The operand is `x` and the base is `1 + x`: `compound`. The kernel forms `1 + x`
    /// as two words and keeps `x`'s low bits, which `powf(1 + x, y)` would round away.
    OnePlus,
    /// The base is a compile-time constant and the operand is ignored: `exp`, `exp2`,
    /// `exp10`. `log2(base)` is a two-word constant, so the log core is skipped entirely.
    Fixed,
}

/// Base `e`. `exp`, and `ln` in the logarithm direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BaseE;

/// Base 2. `exp2` / `log2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Base2;

/// Base 10. `exp10` / `log10`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Base10;

/// Any integer base `2..=32`, from a generated table of two-part constants
/// (`base_consts.rs`, `gen_consts.py`): `Const<3>` is `3^x` and `log_3`, with the same
/// two-word reductions `Base2`/`Base10` have. Base 2 stays exact (`NATURAL` is false, its
/// fraction is `x - round(x)`), and every other base reduces in natural units.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Const<const N: usize>;

/// [`PowerBaseKind::Dynamic`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dynamic;

/// [`PowerBaseKind::OnePlus`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OnePlus;

/// [`PowerBaseKind::Fixed`], over one of the [`Base`] types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fixed<B>(core::marker::PhantomData<B>);

/// What a [`Base`] says about itself independently of the element: which unit its
/// reduction hands on. Split off so a composite element (`Dual`, `Complex`) can pass a
/// kind through to the real kernel's reconstruction, which needs nothing else.
pub trait BaseKind {
    /// Whether [`reduce`](Base::reduce)'s fraction is natural (`base^x = 2^k e^r`, the
    /// default) or already in log2 (`base^x = 2^k 2^f`). Base 2 says `false`: its
    /// fraction `x - k` is exact as it stands, and multiplying it by `ln 2` to hand a
    /// natural `r` on would round it for nothing. The consumer picks the matching
    /// polynomial. The two are the same series in different units.
    const NATURAL: bool = true;
}

/// The base of an exponential or logarithm: its range reduction, and the one factor every
/// domain bound derives from. See the [module docs](self).
///
/// `E` is the **element** type, so this is implemented per `(base, element)` pair.
pub trait Base<E>: BaseKind {
    /// `log_base(e)`: one for base `e`, `log2(e)` for base 2, `log10(e)` for base 10.
    ///
    /// Every domain bound derives from this. Since `log_base(x) = ln(x) * LOG_FACTOR`, each
    /// bound is the format's natural-log bound times `LOG_FACTOR`. `log2(base)` is
    /// `log2(e) / LOG_FACTOR`, and a `2^-k` scale moves the domain by `k * LOG_FACTOR * ln 2`.
    const LOG_FACTOR: E;

    /// Whether `Log base` is purely real.
    ///
    /// Exists so a complex instantiation can `const`-branch: with a real base the imaginary
    /// axis is one multiply and the real axis keeps its own kernel, where a non-real
    /// base needs a complex multiply first. Testing `LOG_FACTOR`'s imaginary part directly
    /// would need const comparison on a generic element, which Rust cannot do, so the impl
    /// states it instead.
    ///
    /// Defaulted to `true`, since every real-element implementation is trivially real.
    const IS_REAL: bool = true;

    /// Overflow ceiling for the single-scale reconstruction the fast policy tiers use.
    ///
    /// Set per base by hand, unlike the other domain bounds. The rule
    /// `round(x * log2(base)) <= MAX_BIASED_EXP` gives `(709.09, 1023, 307.95)` for `f64`
    /// bases `(e, 2, 10)`, but the kernels use `(709.42, 1022, 307.65)`. That is wider than
    /// the rule for base `e` and tighter for 2 and 10. Deriving it would narrow base `e`,
    /// which would return infinity for inputs that currently get a finite result.
    ///
    /// [`Const<N>`](Const) follows the rule with the top exponent one lower:
    /// `1022 / log2(N)` for `f64` and `126 / log2(N)` for `f32`.
    const FAST_MAX_EXP: E;

    /// `base^x = 2^k e^(r + r_lo)` (or `2^k 2^(f + f_lo)`, see
    /// [`NATURAL`](BaseKind::NATURAL)), returning `(k, r, r_lo)` with `k` integer-valued
    /// and `r + r_lo` the reduced argument to extra precision.
    ///
    /// `r_lo` is a small correction the kernel may fold in above `Medium`. Tiers at or
    /// below `Medium` ignore it, so a reduction that has no low word returns `-0.0`
    /// (not `+0.0`: `r + -0.0` folds to `r`, `r + 0.0` does not).
    ///
    /// Required, not defaulted: the bases do not share a reduction. Base 2's is two
    /// operations and no constants, while base `e` and base 10 need a two-part (Cody-Waite)
    /// splitting of `log_base(2)` to keep `r` exact, with different splits.
    fn reduce<P: Policy, V>(x: V) -> (V, V, V)
    where
        V: FloatVector<Element = E>;

    /// The logarithm direction: `log_base(x)` from `log2(x)` given as its integer part
    /// `k` and fraction `f` (the shape [`reduce`](Base::reduce) hands out, and what
    /// `SpecializedTranscendentalMath::log_reduce` produces). `k + f` times
    /// `1 / log2(base)`.
    ///
    /// Defaulted to the one-word product, the form a composite element wants. The
    /// real impls override it with a two-part constant, so `k`'s contribution is exact
    /// and the result carries one rounding (above `Medium`, since the fast tiers take the
    /// one-word product).
    /// The unit `f` arrives in is the base's own [`NATURAL`](BaseKind::NATURAL), as for
    /// the exponential: natural (`ln m`) for every base but 2, whose fraction is log2.
    #[inline(always)]
    fn from_log<P: Policy, V>(k: V, f: V) -> V
    where
        V: FloatVector<Element = E> + FloatConsts,
    {
        if const { Self::NATURAL } {
            k.mul_adde(V::LN_2, f) * V::splat(Self::LOG_FACTOR)
        } else {
            (k + f) * (V::LN_2 * V::splat(Self::LOG_FACTOR))
        }
    }
}

/// What a [`PowerBase`] says about itself independently of the element. The real kernels'
/// reconstruction
/// ([`SpecializedExperimentalMath::power_reduced`](crate::math::specialized::SpecializedExperimentalMath::power_reduced))
/// takes this and nothing more, which is how a composite element hands its kind to the
/// real kernel underneath it.
pub trait PowerKind {
    /// See [`PowerBaseKind`]. The kernel's few kind-dependent gates (a backend's native
    /// `powf`, the reference tier, which special cases exist) key on this, not on any
    /// arithmetic.
    const KIND: PowerBaseKind;

    /// Whether [`reduce`](PowerBase::reduce)'s fraction is natural (`2^k e^r`, `|r| <=
    /// ln2 / 2`) or log2 (`2^k 2^f`, `|f| <= 1/2`). The kernel evaluates the matching
    /// series, and nothing is converted. The power kinds are log2, since that is what a
    /// two-word `log2` of the base produces. A fixed base says whatever its
    /// [`BaseKind::NATURAL`] says.
    const NATURAL: bool;
}

/// **Experimental.** The base of a [`power`](crate::math::ExperimentalMath::power): the
/// operand itself, one plus the operand, or a compile-time constant.
///
/// Shaped like [`Base`]: one opaque [`reduce`](PowerBase::reduce) that owns whatever split
/// arithmetic the kind admits, and nothing about words in the interface. The caller
/// passes one value. `Dynamic` and `OnePlus` reduce through
/// [`SpecializedTranscendentalMath::pow_reduce`], which is where the element specializes: `f32`/`f64` carry the base and the exponent
/// as two words (`1 + x` from `two_sum`, the log core's two-word `log2`), a composite
/// takes that method's one-word default. `Fixed<B>` is the base's own
/// [`Base::reduce`]. Nothing is implemented per element here.
///
/// `E` is the element type, as for [`Base`].
pub trait PowerBase<E>: PowerKind {
    /// The base as one word, for the special cases: sign, zero, infinity, and which
    /// side of 1 it lies on. `OnePlus` is NaN below `x = -1` (IEEE `compound` is
    /// invalid there). A fixed base is positive, finite and above 1 as far as those
    /// rules care, so `Fixed` returns 2.
    fn base<V: FloatVector<Element = E>>(x: V) -> V;

    /// `base(x)^y = 2^k * 2^(f + f_lo)` (or `2^k e^(f + f_lo)`, see
    /// [`NATURAL`](PowerKind::NATURAL)) with `k` integer-valued, returned as
    /// `(k, f, f_lo)`. The whole reduction: the log of the base, its product with `y`, the
    /// integer extraction. `k` is what a `shift` subtracts from and the exponent field
    /// takes, `f` feeds the polynomial, and `f_lo` is the low word of the fraction, `-0.0`
    /// where there is none (see [`Base::reduce`]).
    fn reduce<P: Policy, V>(x: V, y: V) -> (V, V, V)
    where
        V: FloatVector<Element = E> + crate::math::specialized::SpecializedTranscendentalMath<E>;

    /// The logarithm direction: `log_base(x)(y)` from `log2(y)` as `(k, f)` (see
    /// [`Base::from_log`]). A fixed base is its base's. The power kinds divide by the
    /// base's own `log_reduce`.
    fn from_log<P: Policy, V>(x: V, k: V, f: V) -> V
    where
        V: FloatVector<Element = E> + crate::math::specialized::SpecializedTranscendentalMath<E> + FloatConsts;
}

impl BaseKind for BaseE {}
impl BaseKind for Base2 {
    const NATURAL: bool = false;
}
impl BaseKind for Base10 {}
impl<const N: usize> BaseKind for Const<N> {
    // The range check lives here, where every kernel reads it, so `Const<33>` fails to
    // build. Not in `reduce`/`from_log`: `log_n_n::<N>` instantiates those for every
    // `N` through a folded match, and a `const` assert in a dead arm still fires.
    const NATURAL: bool = {
        assert!(
            N >= 2 && N <= crate::math::base_consts::LOG_N_MAX,
            "Const<N>: N must be in 2..=32"
        );
        N != 2
    };
}

impl PowerKind for Dynamic {
    const KIND: PowerBaseKind = PowerBaseKind::Dynamic;
    const NATURAL: bool = false;
}

impl PowerKind for OnePlus {
    const KIND: PowerBaseKind = PowerBaseKind::OnePlus;
    const NATURAL: bool = false;
}

impl<B: BaseKind> PowerKind for Fixed<B> {
    const KIND: PowerBaseKind = PowerBaseKind::Fixed;
    const NATURAL: bool = B::NATURAL;
}

// The power kinds over a REAL element. A composite (`Dual`, `Complex`) implements them
// for its own element, since it decides what "the base as one word" and "invalid below
// -1" mean there: `Re(1 + z) < 0` is a valid complex base.
impl<E: crate::element::float::FloatElementWithBits> PowerBase<E> for Dynamic {
    #[inline(always)]
    fn base<V: FloatVector<Element = E>>(x: V) -> V {
        x
    }

    #[inline(always)]
    fn reduce<P: Policy, V>(x: V, y: V) -> (V, V, V)
    where
        V: FloatVector<Element = E> + crate::math::specialized::SpecializedTranscendentalMath<E>,
    {
        V::pow_reduce::<P, false>(x, y)
    }

    #[inline(always)]
    fn from_log<P: Policy, V>(x: V, k: V, f: V) -> V
    where
        V: FloatVector<Element = E> + crate::math::specialized::SpecializedTranscendentalMath<E> + FloatConsts,
    {
        dynamic_from_log::<P, V, E, false>(x, k, f)
    }
}

impl<E: crate::element::float::FloatElementWithBits> PowerBase<E> for OnePlus {
    #[inline(always)]
    fn base<V: FloatVector<Element = E>>(x: V) -> V {
        // IEEE 754 `compound` is invalid below `x = -1`, integer `n` or not. The
        // `ln_1p` form gives that at no cost, where a power would square the negative base.
        let b = V::ONE + x;
        b.is_negative().select(V::NAN, b)
    }

    #[inline(always)]
    fn reduce<P: Policy, V>(x: V, y: V) -> (V, V, V)
    where
        V: FloatVector<Element = E> + crate::math::specialized::SpecializedTranscendentalMath<E>,
    {
        V::pow_reduce::<P, true>(x, y)
    }

    #[inline(always)]
    fn from_log<P: Policy, V>(x: V, k: V, f: V) -> V
    where
        V: FloatVector<Element = E> + crate::math::specialized::SpecializedTranscendentalMath<E> + FloatConsts,
    {
        dynamic_from_log::<P, V, E, true>(x, k, f)
    }
}

impl<E: FloatElement, B: Base<E>> PowerBase<E> for Fixed<B> {
    #[inline(always)]
    fn base<V: FloatVector<Element = E>>(_x: V) -> V {
        V::TWO
    }

    #[inline(always)]
    fn reduce<P: Policy, V>(_x: V, y: V) -> (V, V, V)
    where
        V: FloatVector<Element = E> + crate::math::specialized::SpecializedTranscendentalMath<E>,
    {
        // The base's own reduction, in whichever unit it keeps exact.
        B::reduce::<P, V>(y)
    }

    #[inline(always)]
    fn from_log<P: Policy, V>(_x: V, k: V, f: V) -> V
    where
        V: FloatVector<Element = E> + crate::math::specialized::SpecializedTranscendentalMath<E> + FloatConsts,
    {
        B::from_log::<P, V>(k, f)
    }
}

/// The two-part reductions, for the bases that need one.
///
/// `k = round(x * log2(base))`, then `r = x + k*hi + k*lo`, with `hi` stored **negated** so
/// the correction is two FMAs. Splitting `log_base(2)` across two words keeps `r` exact. A
/// single rounded constant leaves an error that `k` multiplies, which at large arguments is
/// several ulp of `r` and decides the accuracy of the whole kernel.
///
/// Without `post` (base `e`), from the `split` tier up the low word is handed on instead of
/// folded: `r1 = x + k*hi` is exact with or without FMA (`k*hi` has few bits, and `r1` is
/// a multiple of `ulp(x)` no larger than `x`), so `(r1, k*lo)` carries the argument with
/// only the tiny product's rounding. With `post` the fraction is one word.
macro_rules! two_part_reduce {
    ($x:expr, $log2_base:expr, $hi:expr, $lo:expr, split: $split:ident) => {{
        let k = ($x * V::splat($log2_base)).round();

        let r1 = k.mul_adde(V::splat($hi), $x);

        if const { P::POLICY.precision.ge(PrecisionPolicy::$split) } {
            (k, r1, k * V::splat($lo))
        } else {
            (k, k.mul_adde(V::splat($lo), r1), <V as FloatVector>::NEG_ZERO)
        }
    }};
    ($x:expr, $log2_base:expr, $hi:expr, $lo:expr, $post:expr, split: $split:ident) => {{
        let k = ($x * V::splat($log2_base)).round();

        let r1 = k.mul_adde(V::splat($hi), $x);

        if const { P::POLICY.precision.lt(PrecisionPolicy::$split) } {
            let r = k.mul_adde(V::splat($lo), r1);
            return (k, r * V::splat($post), <V as FloatVector>::NEG_ZERO);
        }

        // `(r1 + k lo) post` as `f + f_lo`: the product's rounding error rides the low
        // word where an FMA forms it in one instruction, and `k lo` goes on unrounded
        // against `r1` either way.
        let (c, post) = (k * V::splat($lo), V::splat($post));

        let words = if const { matches!(V::HAS_NATIVE_FMA, tribool::True) } {
            crate::with_bits!([r1, c, post]: [V; 3] as fn(v: [W; _]) -> [V; 2] {
                let [r1, c, post] = v;
                let (f, e) = r1.two_prod(post);
                [W::cast_into(f), W::cast_into(c.mul_adde(post, e))]
            })
        } else {
            None
        };

        match words {
            Some([f, f_lo]) => (k, f, f_lo),
            None => (k, r1 * post, c * post),
        }
    }};
}

macro_rules! impl_const_base {
    ($($elem:ident: $table:ident, $max_exp:expr, $split:ident;)*) => {$(
        impl<const N: usize> Base<$elem> for Const<N> {
            // Clamped, never out of bounds: see `BaseKind for Const<N>` for where the
            // range is enforced.
            const LOG_FACTOR: $elem = crate::math::base_consts::$table[const_row(N)][4];
            // The rule the hand-set bases approximate: the top biased exponent over
            // `log2(base)`, so `round(x log2 n)` stays inside the field.
            const FAST_MAX_EXP: $elem = $max_exp / crate::math::base_consts::$table[const_row(N)][0];

            #[inline(always)]
            fn reduce<P: Policy, V>(x: V) -> (V, V, V)
            where
                V: FloatVector<Element = $elem>,
            {
                if const { N == 2 } {
                    let k = x.round();
                    return (k, x - k, <V as FloatVector>::NEG_ZERO);
                }
                let row = const { crate::math::base_consts::$table[const_row(N)] };
                two_part_reduce!(x, row[0], -row[1], -row[2], row[3], split: $split)
            }

            #[inline(always)]
            fn from_log<P: Policy, V>(k: V, f: V) -> V
            where
                V: FloatVector<Element = $elem> + FloatConsts,
            {
                if const { N == 2 } {
                    return k + f;
                }
                let row = const { crate::math::base_consts::$table[const_row(N)] };
                from_log_words::<P, V, false>(k, f, V::splat(row[1]), V::splat(row[2]), V::splat(row[4]))
            }
        }
    )*};
}

impl_const_base! {
    f32: LOG_N_F32, 126.0, Best;
    f64: LOG_N_F64, 1022.0, Average;
}

impl Base<f32> for BaseE {
    const LOG_FACTOR: f32 = 1.0;
    const FAST_MAX_EXP: f32 = 88.3;

    #[inline(always)]
    fn reduce<P: Policy, V>(x: V) -> (V, V, V)
    where
        V: FloatVector<Element = f32>,
    {
        // Split from `Best` only: at `Average` the f32 kernel's extra operations for the
        // low word cost more than its accuracy is worth.
        two_part_reduce!(x, core::f32::consts::LOG2_E, -0.693359375, 2.12194440e-4, split: Best)
    }

    // `1 / log2(e) = ln 2`, the two words of the reduction above.
    #[inline(always)]
    fn from_log<P: Policy, V>(k: V, f: V) -> V
    where
        V: FloatVector<Element = f32> + FloatConsts,
    {
        from_log_words::<P, V, true>(k, f, V::splat(0.693359375), V::splat(-2.12194440e-4), V::ONE)
    }
}

impl Base<f64> for BaseE {
    const LOG_FACTOR: f64 = 1.0;
    const FAST_MAX_EXP: f64 = 709.42;

    #[inline(always)]
    fn reduce<P: Policy, V>(x: V) -> (V, V, V)
    where
        V: FloatVector<Element = f64>,
    {
        two_part_reduce!(x, core::f64::consts::LOG2_E, -0.693145751953125, -1.42860682030941723212e-6, split: Average)
    }

    #[inline(always)]
    fn from_log<P: Policy, V>(k: V, f: V) -> V
    where
        V: FloatVector<Element = f64> + FloatConsts,
    {
        from_log_words::<P, V, true>(
            k,
            f,
            V::splat(0.693145751953125),
            V::splat(1.42860682030941723212e-6),
            V::ONE,
        )
    }
}

impl Base<f32> for Base2 {
    const LOG_FACTOR: f32 = core::f32::consts::LOG2_E;
    const FAST_MAX_EXP: f32 = 126.0;

    #[inline(always)]
    fn reduce<P: Policy, V>(x: V) -> (V, V, V)
    where
        V: FloatVector<Element = f32>,
    {
        // `log2(2)` is one, so `x - round(x)` is exact (Sterbenz) and needs no constants.
        // Handed on in log2 units (`NATURAL = false`) to stay exact.
        let k = x.round();
        (k, x - k, <V as FloatVector>::NEG_ZERO)
    }

    // `log2` itself: the sum is the result's one rounding.
    #[inline(always)]
    fn from_log<P: Policy, V>(k: V, f: V) -> V
    where
        V: FloatVector<Element = f32> + FloatConsts,
    {
        k + f
    }
}

impl Base<f64> for Base2 {
    const LOG_FACTOR: f64 = core::f64::consts::LOG2_E;
    const FAST_MAX_EXP: f64 = 1022.0;

    #[inline(always)]
    fn reduce<P: Policy, V>(x: V) -> (V, V, V)
    where
        V: FloatVector<Element = f64>,
    {
        let k = x.round();
        (k, x - k, <V as FloatVector>::NEG_ZERO)
    }

    #[inline(always)]
    fn from_log<P: Policy, V>(k: V, f: V) -> V
    where
        V: FloatVector<Element = f64> + FloatConsts,
    {
        k + f
    }
}

impl Base<f32> for Base10 {
    const LOG_FACTOR: f32 = core::f32::consts::LOG10_E;
    const FAST_MAX_EXP: f32 = 37.9;

    #[inline(always)]
    fn reduce<P: Policy, V>(x: V) -> (V, V, V)
    where
        V: FloatVector<Element = f32>,
    {
        two_part_reduce!(
            x,
            core::f32::consts::LOG2_10,
            -0.301025391,
            -4.60503907e-6,
            core::f32::consts::LN_10,
            split: Best
        )
    }

    // `1 / log2(10) = log10(2)`, the two words of the reduction above.
    #[inline(always)]
    fn from_log<P: Policy, V>(k: V, f: V) -> V
    where
        V: FloatVector<Element = f32> + FloatConsts,
    {
        from_log_words::<P, V, false>(
            k,
            f,
            V::splat(0.301025391),
            V::splat(4.60503907e-6),
            V::splat(core::f32::consts::LOG10_E),
        )
    }
}

impl Base<f64> for Base10 {
    const LOG_FACTOR: f64 = core::f64::consts::LOG10_E;
    const FAST_MAX_EXP: f64 = 307.65;

    #[inline(always)]
    fn reduce<P: Policy, V>(x: V) -> (V, V, V)
    where
        V: FloatVector<Element = f64>,
    {
        two_part_reduce!(
            x,
            core::f64::consts::LOG2_10,
            -0.30102999554947019,
            -1.1451100899212592e-10,
            core::f64::consts::LN_10,
            split: Average
        )
    }

    #[inline(always)]
    fn from_log<P: Policy, V>(k: V, f: V) -> V
    where
        V: FloatVector<Element = f64> + FloatConsts,
    {
        from_log_words::<P, V, false>(
            k,
            f,
            V::splat(0.30102999554947019),
            V::splat(1.1451100899212592e-10),
            V::splat(core::f64::consts::LOG10_E),
        )
    }
}
/// `k (c_hi + c_lo) + f d` with one rounding above `Average`: the real bases'
/// [`Base::from_log`]. `c` is `log_base 2` as two words, `d` is `1 / ln(base)` (`UNIT_D`
/// says it is one and the multiply is skipped: base `e`). Every product is error-free and
/// the words are summed once, on any real vector type. A composite (no bit access) takes
/// the one-word form. At `Average` fdlibm's shape (`k`'s part off the critical path, one
/// FMA from `f`, each rounding `2^-53` of the result), and at `Medium` and below one FMA.
#[inline(always)]
pub(crate) fn from_log_words<P: Policy, V: FloatVector, const UNIT_D: bool>(k: V, f: V, c_hi: V, c_lo: V, d: V) -> V {
    if const { P::POLICY.precision.le(PrecisionPolicy::Medium) } {
        return if const { UNIT_D } {
            k.mul_adde(c_hi + c_lo, f)
        } else {
            f.mul_adde(d, k * (c_hi + c_lo))
        };
    }

    if const { P::POLICY.precision.eq(PrecisionPolicy::Average) } {
        // `f d + (k c_hi + k c_lo)`: `k`'s two products first (`k c_hi` is exact for the
        // Cody-Waite high words), then one add or FMA from `f`, the late operand.
        let mut kc = k.mul_adde(c_lo, k * c_hi);

        if const { P::POLICY.check_overflow } {
            // An infinite `k` (the log of 0 or inf) is the answer as it stands: against a
            // zero or negative `c_lo` it would come out NaN.
            kc = k.is_finite().select(kc, k);
        }

        return if const { UNIT_D } { f + kc } else { f.mul_adde(d, kc) };
    }

    let words = crate::with_bits!([k, f, c_hi, c_lo, d]: [V; 5] as fn(v: [W; _]) -> [V; 1] {
        let [k, f, c_hi, c_lo, d] = v;
        let (kc, kc_lo) = k.two_prod(c_hi);
        // (`two_prod(f, 1)` is `(f, 0)` exactly, and the kernel cannot see `UNIT_D`.)
        let (fd, fd_lo) = f.two_prod(d);
        let (s, s_lo) = kc.two_sum(fd);
        let tail = k.mul_adde(c_lo, (s_lo + kc_lo) + fd_lo);
        // A non-finite `k` (the log of 0, inf or a negative) is the answer as it stands:
        // the constant is positive, and its product residual would be NaN.
        [W::cast_into(k.is_finite().select(s + tail, k))]
    });

    match words {
        Some([r]) => r,
        None => k.is_finite().select(f.mul_adde(d, k * (c_hi + c_lo)), k),
    }
}

/// [`PowerBase::from_log`] for the `Dynamic` and `OnePlus` kinds: `log2(y) / log2(base)`
/// with the base's log from the same reduction. Public for the composite crates' own
/// impls of those kinds.
#[doc(hidden)]
#[inline(always)]
pub fn dynamic_from_log<P: Policy, V, E, const ONE_PLUS: bool>(x: V, k: V, f: V) -> V
where
    V: FloatVector<Element = E> + SpecializedTranscendentalMath<E>,
{
    // Both in log2 units (`Dynamic`/`OnePlus` are not natural kinds), the unit cancels.
    let (kx, fx) = V::log_reduce::<P, ONE_PLUS, false>(x);
    (k + f) / (kx + fx)
}

/// The table row of `Const<N>`, clamped into the table (the range is enforced by
/// `BaseKind for Const<N>`).
const fn const_row(n: usize) -> usize {
    let n = if n < 2 {
        2
    } else if n > crate::math::base_consts::LOG_N_MAX {
        crate::math::base_consts::LOG_N_MAX
    } else {
        n
    };
    n - 2
}

/// `(round(l2 y), l2 y - round(l2 y), -0)`, the one-word reduction behind
/// [`SpecializedTranscendentalMath::pow_reduce`](crate::math::specialized::SpecializedTranscendentalMath::pow_reduce)'s
/// default.
#[inline(always)]
pub(crate) fn single_word_reduce<V: FloatVector>(l2: V, y: V) -> (V, V, V) {
    let t = l2 * y;
    let k = t.round();
    (k, t - k, <V as FloatVector>::NEG_ZERO)
}
