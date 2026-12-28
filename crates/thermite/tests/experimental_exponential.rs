//! `ExperimentalMath::exponential<B, SCALE, M1>` against the shipped `exp` family.
//!
//! The experimental kernel is a copy of `exp_f_internal`/`exp_d_internal` with the base
//! lifted into a trait and the two modifiers into const parameters. So the test that matters
//! is differential: **every combination the shipped family can already express must agree
//! with it**, at every tier and both formats. Six of the seven shipped modes map onto a
//! `(base, scale, m1)` triple, and the seventh - `exp_scaled::<S>` - is the one this design
//! generalises.
//!
//! The combinations the shipped family _cannot_ express (`Base2`/`Base10` with a scale) have
//! no counterpart to differ from, so those are checked against `base^x * 2^-SCALE` computed
//! in the wider format instead.
#![cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "wasm32", feature = "wasm"),
    target_arch = "aarch64"
))]

use thermite::Vector;
use thermite::math::ExperimentalMathWithPolicy as _;
use thermite::math::base::{Base2, Base10, BaseE};
use thermite::math::policy::policies::{HighPerformance, Performance, Precision, Reference, UltraPerformance};
use thermite::prelude::*;

type V = Vector<f64>;
type W = Vector<f32>;

/// Arguments spanning the reduction, both signs, and the ends of each base's domain.
/// Includes the strip between the least normal and the least subnormal in each base, because
/// that is where the derived `M1` floor moved: the shipped tables put `exp2_m1`'s floor at
/// -1075 (the subnormal one), while `ln(2^-1022) * log2(e)` puts it at -1022. Both must give
/// exactly -1, one through the reconstruction and the other through the underflow path, and
/// these points pin both.
const XS64: [f64; 18] = [
    0.0, 1e-8, 0.5, 1.0, -1.0, 10.0, -10.0, 100.0, -100.0, 300.0, -300.0, 700.0, -700.0, -709.0, -710.0, -740.0,
    -750.0, -1e6,
];
const XS32: [f32; 11] = [0.0, 1e-6, 0.5, 1.0, -1.0, 10.0, -10.0, 40.0, -40.0, 87.0, -87.0];

/// The shipped modes, reproduced. Bit equality is the bar: same polynomial, same
/// reconstruction, same constants. Only the spelling of the reduction moved.
#[test]
fn it_reproduces_the_shipped_family_bit_for_bit_f64() {
    macro_rules! tier {
        ($p:ty) => {
            for &x in &XS64 {
                let v = V::splat(x);

                let cases: [(&str, f64, f64); 6] = [
                    (
                        "exp",
                        v.exponential_p::<$p, BaseE, 0, false>().extract::<0>(),
                        v.exp_p::<$p>().extract::<0>(),
                    ),
                    (
                        "exph",
                        v.exponential_p::<$p, BaseE, 1, false>().extract::<0>(),
                        v.exph_p::<$p>().extract::<0>(),
                    ),
                    (
                        "exp2",
                        v.exponential_p::<$p, Base2, 0, false>().extract::<0>(),
                        v.exp2_p::<$p>().extract::<0>(),
                    ),
                    (
                        "exp10",
                        v.exponential_p::<$p, Base10, 0, false>().extract::<0>(),
                        v.exp10_p::<$p>().extract::<0>(),
                    ),
                    (
                        "exp_m1",
                        v.exponential_p::<$p, BaseE, 0, true>().extract::<0>(),
                        v.exp_m1_p::<$p>().extract::<0>(),
                    ),
                    (
                        "exp2_m1",
                        v.exponential_p::<$p, Base2, 0, true>().extract::<0>(),
                        v.exp2_m1_p::<$p>().extract::<0>(),
                    ),
                ];

                for (name, got, want) in cases {
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "{} {name}({x}): experimental {got:e}, shipped {want:e}",
                        stringify!($p)
                    );
                }

                // `exp_scaled` is the shipped spelling of the generalised axis.
                for shift in [-8i32, 0, 8, 32] {
                    let got = match shift {
                        -8 => v.exponential_p::<$p, BaseE, -8, false>(),
                        0 => v.exponential_p::<$p, BaseE, 0, false>(),
                        8 => v.exponential_p::<$p, BaseE, 8, false>(),
                        _ => v.exponential_p::<$p, BaseE, 32, false>(),
                    }
                    .extract::<0>();

                    let want = match shift {
                        -8 => v.exp_scaled_p::<$p, -8>(),
                        0 => v.exp_scaled_p::<$p, 0>(),
                        8 => v.exp_scaled_p::<$p, 8>(),
                        _ => v.exp_scaled_p::<$p, 32>(),
                    }
                    .extract::<0>();

                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "{} exp_scaled::<{shift}>({x}): experimental {got:e}, shipped {want:e}",
                        stringify!($p)
                    );
                }
            }
        };
    }

    tier!(UltraPerformance);
    tier!(HighPerformance);
    tier!(Performance);
    tier!(Precision);
}

#[test]
fn it_reproduces_the_shipped_family_bit_for_bit_f32() {
    macro_rules! tier {
        ($p:ty) => {
            for &x in &XS32 {
                let v = W::splat(x);

                // `exph` carries a tolerance of one ulp at the two fast tiers, and ONLY
                // there. It is a known defect in the shipped kernel, not slack for the
                // experimental one, and the experimental value is the correct side.
                //
                // `exp_f_internal`'s fast path applies EXPH's halving as `t -= ONE` where
                // `t` is a full-precision float, so the subtraction ROUNDS and moves the
                // fractional part the 2^f polynomial is evaluated at. This kernel subtracts
                // from the integer exponent after the floor, which is exact. The accurate
                // tiers agree bit for bit because there the shipped `r` comes from `.round()`
                // and is already integer-valued.
                //
                // If this ever starts requiring MORE than one ulp, the experimental kernel
                // has drifted and the tolerance is not the answer.
                let exph_ulps: u32 = if <$p as thermite::math::policy::Policy>::POLICY
                    .precision
                    .le(thermite::math::policy::PrecisionPolicy::Medium)
                {
                    1
                } else {
                    0
                };

                let cases: [(&str, f32, f32, u32); 6] = [
                    (
                        "exp",
                        v.exponential_p::<$p, BaseE, 0, false>().extract::<0>(),
                        v.exp_p::<$p>().extract::<0>(),
                        0,
                    ),
                    (
                        "exph",
                        v.exponential_p::<$p, BaseE, 1, false>().extract::<0>(),
                        v.exph_p::<$p>().extract::<0>(),
                        exph_ulps,
                    ),
                    (
                        "exp2",
                        v.exponential_p::<$p, Base2, 0, false>().extract::<0>(),
                        v.exp2_p::<$p>().extract::<0>(),
                        0,
                    ),
                    (
                        "exp10",
                        v.exponential_p::<$p, Base10, 0, false>().extract::<0>(),
                        v.exp10_p::<$p>().extract::<0>(),
                        0,
                    ),
                    (
                        "exp_m1",
                        v.exponential_p::<$p, BaseE, 0, true>().extract::<0>(),
                        v.exp_m1_p::<$p>().extract::<0>(),
                        0,
                    ),
                    (
                        "exp2_m1",
                        v.exponential_p::<$p, Base2, 0, true>().extract::<0>(),
                        v.exp2_m1_p::<$p>().extract::<0>(),
                        0,
                    ),
                ];

                for (name, got, want, ulps) in cases {
                    if ulps == 0 {
                        assert_eq!(
                            got.to_bits(),
                            want.to_bits(),
                            "{} {name}({x}): experimental {got:e}, shipped {want:e}",
                            stringify!($p)
                        );
                    } else {
                        let d = (got.to_bits() as i64 - want.to_bits() as i64).unsigned_abs();
                        assert!(
                            d <= ulps as u64,
                            "{} {name}({x}): experimental {got:e}, shipped {want:e} ({d} ulps, allowed {ulps})",
                            stringify!($p)
                        );
                    }
                }
            }
        };
    }

    tier!(UltraPerformance);
    tier!(HighPerformance);
    tier!(Performance);
    tier!(Precision);
}

/// `M1` with a scale is `(base^x - 1) * 2^-SCALE`: the unit is scaled with the power. The
/// `Reference` tier once subtracted an unscaled 1. Base 2 at integer `x` makes both sides
/// exact: `(2^3 - 1) * 2^-8 = 7/256`, `(2^-2 - 1) * 2^4 = -12`.
#[test]
fn scaled_m1_scales_the_unit_at_every_tier() {
    macro_rules! tier {
        ($p:ty) => {
            let got = V::splat(3.0).exponential_p::<$p, Base2, 8, true>().extract::<0>();
            assert_eq!(got, 7.0 / 256.0, "{}: f64 (2^3 - 1) * 2^-8", stringify!($p));
            let got = V::splat(-2.0)
                .exponential_p::<$p, Base2, -4, true>()
                .extract::<0>();
            assert_eq!(got, -12.0, "{}: f64 (2^-2 - 1) * 2^4", stringify!($p));
            let got = W::splat(3.0).exponential_p::<$p, Base2, 8, true>().extract::<0>();
            assert_eq!(got, 7.0 / 256.0, "{}: f32 (2^3 - 1) * 2^-8", stringify!($p));
        };
    }
    tier!(Reference);
    tier!(Precision);
    tier!(Performance);
}

/// A shift past the exponent field: the unit `2^-130` is subnormal in f32, and the result is
/// `2^(100 - 130)` with the unit far below its last bit.
#[test]
fn a_shift_outside_the_exponent_field() {
    for got in [
        W::splat(100.0).exponential_p::<Performance, Base2, 130, true>(),
        W::splat(100.0).exponential_p::<Precision, Base2, 130, true>(),
        W::splat(100.0).exponential_p::<Reference, Base2, 130, true>(),
    ] {
        assert_eq!(got.extract::<0>(), 2f32.powi(-30));
    }
}

/// The scaled and minus-one forms at `Reference` match `Precision` where composing them from
/// libm's `exp` would overflow or cancel.
#[test]
fn reference_scaled_and_minus_one_forms() {
    let half_max = V::splat(709.9).exph_p::<Reference>().extract::<0>();
    let want = (709.9f64 / 2.0).exp();
    assert!((half_max / want / want - 0.5).abs() < 1e-13, "exph(709.9) = {half_max:e}");
    assert!(V::splat(720.0).exp_scaled_p::<Reference, 32>().extract::<0>().is_finite());

    let x = 1e-10f64;
    let got = V::splat(x).exp2_m1_p::<Reference>().extract::<0>();
    let want = (x * core::f64::consts::LN_2).exp_m1();
    assert!((got / want - 1.0).abs() < 1e-15, "exp2_m1({x}) = {got:e}, want {want:e}");
}

/// The combinations the shipped family cannot express. `2^x` overflows at 1024 while
/// `2^x * 2^-32` does not until 1056.
#[test]
fn a_scaled_base_two_reaches_past_exp2s_overflow() {
    for &x in &[1020.0f64, 1030.0, 1050.0, 1055.0] {
        let got = V::splat(x)
            .exponential_p::<Precision, Base2, 32, false>()
            .extract::<0>();
        let want = (x - 32.0).exp2();

        assert!(
            got.is_finite(),
            "exp2_scaled::<32>({x}) = {got}; 2^{x} * 2^-32 = {want:e} is inside f64"
        );
        assert!(
            ((got - want) / want).abs() < 1e-14,
            "exp2_scaled::<32>({x}) = {got:e}, want {want:e}"
        );
    }

    // Unscaled `exp2` gives up at 1024, the baseline the scaled form is measured against.
    assert!(V::splat(1030.0).exp2_p::<Precision>().extract::<0>().is_infinite());

    // And the scaled form still stops where its own result does.
    assert!(
        V::splat(1057.0)
            .exponential_p::<Precision, Base2, 32, false>()
            .extract::<0>()
            .is_infinite(),
        "2^1057 * 2^-32 overflows"
    );

    // Base 10 likewise: 10^x dies at 308.25, 10^x * 2^-32 at 317.9.
    //
    // The reference is built from exactly-representable pieces rather than
    // `(x * LOG2_10 - 32).exp2()`: that product rounds at `ulp(1052.9)` = 2.3e-13, which is a
    // 1.6e-13 relative error in the result, larger than the kernel's, so it would be
    // measuring the reference. `10^k` is exact for `k <= 22` and scaling by `2^-32` is exact,
    // so `(1e300 * 2^-32) * 10^(x-300)` carries only 1e300's own representation error.
    for &(x, tail) in &[(309.0f64, 1e9f64), (315.0, 1e15), (317.0, 1e17)] {
        let got = V::splat(x)
            .exponential_p::<Precision, Base10, 32, false>()
            .extract::<0>();
        let want = (1e300 * (-32f64).exp2()) * tail;

        assert!(got.is_finite(), "exp10_scaled::<32>({x}) = {got}; want {want:e}");
        assert!(
            ((got - want) / want).abs() < 1e-14,
            "exp10_scaled::<32>({x}) = {got:e}, want {want:e}"
        );
    }
    assert!(V::splat(309.0).exp10_p::<Precision>().extract::<0>().is_infinite());
}

/// The scale is an exact power of two in every base, so scaling back must recover the
/// unscaled value bit for bit wherever that value is finite.
#[test]
fn the_scale_is_exact_in_every_base() {
    macro_rules! base {
        ($b:ty, $xs:expr) => {
            for &x in $xs {
                let v = V::splat(x);
                let plain = v.exponential_p::<Precision, $b, 0, false>().extract::<0>();
                let scaled = v.exponential_p::<Precision, $b, 8, false>().extract::<0>();

                // The scale is exact only while BOTH values are normal. Shifting a result
                // that is already near the bottom of the range pushes it into the subnormals,
                // where the mantissa is truncated and no multiply brings it back:
                // `exp(-709)` is 1.2e-308, and `2^-8` of that is 4.8e-311, six bits short.
                // That is a property of the format, not of the kernel, so it is a
                // precondition on the claim rather than a tolerance on it.
                if !plain.is_normal() || !scaled.is_normal() {
                    continue;
                }
                assert_eq!(
                    (scaled * 256.0).to_bits(),
                    plain.to_bits(),
                    "{}({x}): scaled {scaled:e} * 2^8 should be {plain:e}",
                    stringify!($b)
                );
            }
        };
    }

    base!(BaseE, &XS64);
    base!(Base2, &[0.0f64, 1.0, -1.0, 10.0, 500.0, -500.0]);
    base!(Base10, &[0.0f64, 1.0, -1.0, 10.0, 200.0, -200.0]);
}

/// `SCALE` and `M1` together: `(base^x - 1) * 2^-SCALE`.
///
/// Not `base^x * 2^-SCALE - 1`, which is meaningless. The useful reading scales the result
/// of `expm1`, which is the form `phi_n(z) = expm1(z)/z^n` wants:
/// `expm1` leaves float64 at 709.78 while `phi_1` is representable to 716.4.
///
/// Expected values are derived from the unscaled `M1` form times an exact power of two, never
/// read back from the scaled kernel.
#[test]
fn the_scaled_and_m1_axes_compose() {
    // Scaling back recovers `expm1` to a few ulp, NOT bit for bit, and the difference is
    // worth naming because the plain scaled form (M1 = false) _is_ bit-exact.
    //
    // `(z+1)*n2a*n2b - C` telescopes exactly in real arithmetic. In floating point the inner
    // `n2a - 1` is a rounded intermediate, and `pow2n_d_safe` splits a SHIFTED `r` into
    // different halves, so `n2a` is a different number and that subtraction rounds in a
    // different place. There is no freedom to fix it: the telescoping forces the inner
    // constant to be exactly one, so it cannot absorb the scale.
    //
    // Bit-exact since the two-arm select landed. It was 2 ulp while the accurate tiers used
    // the cancelling reconstruction.
    for &x in &[-40.0f64, -1.0, -1e-9, 0.0, 1e-9, 1.0, 40.0, 700.0, 709.0] {
        let v = V::splat(x);

        let plain = v.exponential_p::<Precision, BaseE, 0, true>().extract::<0>();
        let scaled = v.exponential_p::<Precision, BaseE, 8, true>().extract::<0>();

        if !plain.is_normal() || !scaled.is_normal() {
            continue;
        }

        let back = scaled * 256.0;
        let ulps = (back.to_bits() as i64 - plain.to_bits() as i64).unsigned_abs();

        assert!(
            ulps == 0,
            "expm1_scaled::<8>({x}) = {scaled:e}; * 2^8 gives {back:e}, expm1({x}) = {plain:e} ({ulps} ulps)"
        );
    }

    // Where the combination pays: past where `expm1` overflows. `e^x - 1` is `e^x` to far
    // inside a ulp out here, so the reference is `2^(x log2 e - 32)`, which is exact because
    // the exponent is formed once and `exp2` of it rounds only at the end.
    for &x in &[710.0f64, 715.0, 720.0, 730.0] {
        let got = V::splat(x).exponential_p::<Precision, BaseE, 32, true>().extract::<0>();
        let want = (x * core::f64::consts::LOG2_E - 32.0).exp2();

        assert!(
            got.is_finite(),
            "expm1_scaled::<32>({x}) = {got}; (e^{x} - 1) * 2^-32 = {want:e} is inside f64"
        );
        assert!(
            ((got - want) / want).abs() < 1e-12,
            "expm1_scaled::<32>({x}) = {got:e}, want {want:e}"
        );
    }

    // The unscaled `expm1` gives up at 709.78, which is why the above is worth having.
    assert!(V::splat(712.0).exp_m1_p::<Precision>().extract::<0>().is_infinite());

    // The floor is `-2^-SCALE`, not `-1`: below the domain `e^x` has vanished and the answer
    // is `(0 - 1) * 2^-SCALE`.
    let floor = V::splat(-1e6)
        .exponential_p::<Precision, BaseE, 8, true>()
        .extract::<0>();
    assert_eq!(floor, -1.0 / 256.0, "the scaled M1 floor is -2^-8, got {floor:e}");

    // Base 2 composes the same way, and `exp2_m1` is the shipped form to difference against.
    for &x in &[-30.0f64, -1.0, 0.0, 1.0, 30.0, 1000.0] {
        let v = V::splat(x);

        let plain = v.exp2_m1_p::<Precision>().extract::<0>();
        let scaled = v.exponential_p::<Precision, Base2, 4, true>().extract::<0>();

        if !plain.is_normal() || !scaled.is_normal() {
            continue;
        }

        let back = scaled * 16.0;
        let ulps = (back.to_bits() as i64 - plain.to_bits() as i64).unsigned_abs();

        assert!(
            ulps == 0,
            "exp2_m1_scaled::<4>({x}) = {scaled:e}; * 2^4 gives {back:e}, exp2_m1({x}) = {plain:e} ({ulps} ulps)"
        );
    }
}

/// The fast tiers' domain SLIDES with the scale. It does not stay centred on zero.
///
/// Those tiers place the result with a single `pow2n`, whose exponent lives in
/// `[-1023, 1023]`, and `SCALE` is subtracted from it, so the reachable arguments are
/// `[-FAST_MAX + shift, FAST_MAX + shift]`, both ends moved together. Gating on
/// `|x| <= FAST_MAX + shift` gets both ends wrong at once and in opposite directions: it
/// admits arguments below the low clamp (which then saturates, returning ~2^-1023 for an
/// answer that had underflowed) and rejects arguments above it that were in range (returning
/// zero for a finite value).
///
/// Base 2 makes the references exact: `shift` is `SCALE * LOG_FACTOR * ln 2` and base 2's
/// `LOG_FACTOR` is `log2(e)`, so the shift is `SCALE` itself, and an integer argument reduces
/// to `xr = 0` exactly. The whole result is the reconstructed power of two and nothing else.
///
/// The policy is any with `precision <= Medium` and `check_overflow` set, and
/// `MediumPrecision<Precision>` is just a short way to spell one.
#[test]
fn the_fast_tier_window_slides_with_the_scale() {
    use thermite::math::policy::policies::MediumPrecision;

    type P = MediumPrecision<Precision>;

    // A NEGATIVE scale reaches FURTHER DOWN. `2^-1026 * 2^8` is 2^-1018, an ordinary normal
    // number one `pow2n_d` places exactly. A symmetric gate would reject it for |x| > 1014.
    let got = V::splat(-1026.0).exponential_p::<P, Base2, -8, false>().extract::<0>();
    let want = (-1018.0f64).exp2();

    assert!(want.is_normal());
    assert_eq!(
        got.to_bits(),
        want.to_bits(),
        "exp2_scaled::<-8>(-1026) = {got:e}, want {want:e} exactly"
    );

    // A POSITIVE scale reaches LESS FAR DOWN. `2^-1020 * 2^-8` is 2^-1028, past what one
    // `pow2n_d` can form, so the tier gives it up as it gives up every subnormal. What it
    // must not do is hand back the saturated `2^-1023`, 32x the true value.
    let got = V::splat(-1020.0).exponential_p::<P, Base2, 8, false>().extract::<0>();
    let want = (-1028.0f64).exp2();

    assert!(want > 0.0 && !want.is_normal());
    assert!(got <= want, "exp2_scaled::<8>(-1020) = {got:e}, cannot exceed {want:e}");

    // Base `e` in float32, where the shift is `SCALE * ln 2` and the window is +-88.3.
    // `e^-90 * 2^8` is 2.1e-37, a normal number. A symmetric gate would reject it for |x| > 82.8.
    let got = W::splat(-90.0).exponential_p::<P, BaseE, -8, false>().extract::<0>();
    let want = (-90.0f32 + 8.0 * core::f32::consts::LN_2).exp();

    assert!(want.is_normal());
    assert!(
        ((got - want) / want).abs() < 1e-5,
        "exp_scaled f32::<-8>(-90) = {got:e}, want {want:e}"
    );

    // And `e^-88 * 2^-8` is 2.4e-41, subnormal. A symmetric gate would return 2^-127.
    let got = W::splat(-88.0).exponential_p::<P, BaseE, 8, false>().extract::<0>();
    let want = (-88.0f32 - 8.0 * core::f32::consts::LN_2).exp();

    assert!(want > 0.0 && !want.is_normal());
    assert!(
        got <= want,
        "exp_scaled f32::<8>(-88) = {got:e}, cannot exceed {want:e}"
    );
}

/// The scaled `M1` form must be exact at EVERY tier, not just the fast ones.
///
/// This is the test that drove the two-arm select. Before it, the two accurate tiers used a
/// reconstruction that subtracts the scale from one half of a split power of two, and near
/// zero that cancels - 8.3e-8 relative error at x = -1e-9, where the fast tiers were exact.
#[test]
fn the_scaled_m1_form_is_exact_at_every_tier() {
    macro_rules! tier {
        ($p:ty) => {
            for &x in &[-1e-9f64, 1e-9, -1e-5, 1e-5, -1.0, 1.0, -30.0, 30.0] {
                let v = V::splat(x);

                // The reference is the unscaled `M1` at the SAME tier, times an exact power
                // of two, so this measures the scale axis alone, not the kernel's accuracy.
                let want = v.exponential_p::<$p, BaseE, 0, true>().extract::<0>();
                let got = v.exponential_p::<$p, BaseE, 8, true>().extract::<0>() * 256.0;

                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "{} expm1_scaled::<8>({x:e}) * 2^8 = {got:e}, expm1 = {want:e}",
                    stringify!($p)
                );
            }
        };
    }

    tier!(UltraPerformance);
    tier!(HighPerformance);
    tier!(Performance);
    tier!(Precision);
}
