//! `exp` must reach the whole representable range at every tier that checks overflow.
//!
//! A single exponent-field construction of `2^r` caps `r` at the top exponent, and
//! therefore caps the INPUT at 88.3 / 709.42, short of `ln(MAX)` by 0.42 and 0.36. Every
//! result above 2.24e38 / 1.25e308 then comes back `inf` while the true answer is finite,
//! a wrong answer rather than reduced precision. The `<= Average` tiers, which include
//! `DefaultPolicy` on x86, did that until they were moved onto the two-scale
//! reconstruction the accurate tiers already used.
#![cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    target_arch = "wasm32",
    target_arch = "aarch64"
))]

mod harness;

use thermite::math::policy::DefaultPolicy;
use thermite::math::policy::policies::{Precision, Reference, Size};

/// Largest input whose `exp` is still finite, found by bisection.
fn last_finite_f32(f: impl Fn(f32) -> f32) -> f32 {
    let (mut lo, mut hi) = (0.0f32, 95.0f32);
    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        if f(mid).is_finite() && f(mid) != 0.0 {
            lo = mid
        } else {
            hi = mid
        }
    }
    lo
}

fn last_finite_f64(f: impl Fn(f64) -> f64) -> f64 {
    let (mut lo, mut hi) = (0.0f64, 760.0f64);
    for _ in 0..96 {
        let mid = 0.5 * (lo + hi);
        if f(mid).is_finite() && f(mid) != 0.0 {
            lo = mid
        } else {
            hi = mid
        }
    }
    lo
}

/// `ln(FLT_MAX)` and `ln(DBL_MAX)`.
const LN_MAX_F32: f32 = 88.72284;
const LN_MAX_F64: f64 = 709.782712893384;

for_each_backend_concrete! {

fn exp_reaches_ln_max_at_every_overflow_checking_tier() {
    // Within 0.01 of the true limit. The remaining sliver is the rounded gate constant
    // (88.72 / 709.78), which is shared by every tier here and is not a tier divergence.
    macro_rules! check32 {
        ($name:literal, $p:ty) => {{
            let got = last_finite_f32(|x| f32x8::splat(x).exp_p::<$p>().into_array()[0]);
            assert!(
                (LN_MAX_F32 - got) < 0.01,
                "{} f32: exp finite only to {got}, want ~{LN_MAX_F32} (short by {})",
                $name,
                LN_MAX_F32 - got
            );
        }};
    }
    macro_rules! check64 {
        ($name:literal, $p:ty) => {{
            let got = last_finite_f64(|x| f64x4::splat(x).exp_p::<$p>().into_array()[0]);
            assert!(
                (LN_MAX_F64 - got) < 0.01,
                "{} f64: exp finite only to {got}, want ~{LN_MAX_F64} (short by {})",
                $name,
                LN_MAX_F64 - got
            );
        }};
    }

    check32!("DefaultPolicy", DefaultPolicy);
    check32!("Size", Size);
    check32!("Precision", Precision);
    check32!("Reference", Reference);

    check64!("DefaultPolicy", DefaultPolicy);
    check64!("Size", Size);
    check64!("Precision", Precision);
    check64!("Reference", Reference);
}

/// `exp(0) == 1` exactly at every tier. From `Medium` up, `exp(1)` is `e` correctly
/// rounded in f32 and within one ulp in f64.
fn exp_of_zero_and_one_is_exact() {
    use thermite::math::policy::policies::{MediumPrecision, UltraPerformance};

    let mut bad = Vec::new();

    macro_rules! check {
        ($name:literal, $p:ty, $one:expr) => {{
            let z32 = f32x8::splat(0.0).exp_p::<$p>().into_array()[0];
            let z64 = f64x4::splat(0.0).exp_p::<$p>().into_array()[0];
            if z32 != 1.0 {
                bad.push(format!("{} f32: exp(0) = {z32:e}", $name));
            }
            if z64 != 1.0 {
                bad.push(format!("{} f64: exp(0) = {z64:e}", $name));
            }

            if $one {
                let e32 = f32x8::splat(1.0).exp_p::<$p>().into_array()[0];
                let e64 = f64x4::splat(1.0).exp_p::<$p>().into_array()[0];
                if e32 != core::f32::consts::E {
                    bad.push(format!("{} f32: exp(1) = {e32:e}", $name));
                }
                // f64 within 1 ulp: `libm::exp(1)` (musl, and the `Reference` tier) is
                // itself one ulp high, since neither promises correct rounding.
                if e64.to_bits().abs_diff(core::f64::consts::E.to_bits()) > 1 {
                    bad.push(format!("{} f64: exp(1) = {e64:e}", $name));
                }
            }
        }};
    }

    check!("UltraPerformance", UltraPerformance, false);
    check!("Medium", MediumPrecision<Precision>, true);
    check!("DefaultPolicy", DefaultPolicy, true);
    check!("Precision", Precision, true);
    check!("Size", Size, true);
    check!("Reference", Reference, true);

    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// The top binade, where a range gate set too low returns infinity for finite results.
fn the_top_binade_of_exp_is_finite_and_correct() {
    let xs32: [f32; 8] = [88.0, 88.3, 88.4, 88.5, 88.6, 88.7, 88.72, 87.5];
    for (name, got) in [
        ("DefaultPolicy", f32x8::new(xs32).exp().into_array()),
        ("Size", f32x8::new(xs32).exp_p::<Size>().into_array()),
        ("Precision", f32x8::new(xs32).exp_p::<Precision>().into_array()),
    ] {
        for (i, &v) in got.iter().enumerate() {
            let want = libm::expf(xs32[i]);
            assert!(v.is_finite(), "f32 {name}: exp({}) = {v}, want {want}", xs32[i]);
            let rel = ((v as f64 - want as f64) / want as f64).abs();
            assert!(
                rel < 1e-5,
                "f32 {name}: exp({}) = {v}, want {want} (rel {rel})",
                xs32[i]
            );
        }
    }

    let xs64: [f64; 4] = [709.0, 709.4, 709.6, 709.7];
    for (name, got) in [
        ("DefaultPolicy", f64x4::new(xs64).exp().into_array()),
        ("Size", f64x4::new(xs64).exp_p::<Size>().into_array()),
        ("Precision", f64x4::new(xs64).exp_p::<Precision>().into_array()),
    ] {
        for (i, &v) in got.iter().enumerate() {
            let want = libm::exp(xs64[i]);
            assert!(v.is_finite(), "f64 {name}: exp({}) = {v}, want {want}", xs64[i]);
            let rel = ((v - want) / want).abs();
            assert!(
                rel < 1e-12,
                "f64 {name}: exp({}) = {v}, want {want} (rel {rel})",
                xs64[i]
            );
        }
    }
}

/// `compound(x, n) = (1 + x)^n` routes through `exp`, so it inherited the early
/// overflow: `compound(6.77, 43.2)` returned `inf` where the answer is 2.72e38, well
/// inside float32. Kept as its own test because the failure was reported against
/// `compound`, and a future reader should be able to find it under that name.
fn compound_reaches_the_top_of_the_range() {
    let x: [f32; 8] = [6.7693954, 2.1459005, 4.1036143, 2.605822, 1.9016389, 5.0, 1.0, 0.5];
    let n: [f32; 8] = [43.166588, 77.04856, 54.38955, 52.417728, 74.708397, 49.0, 127.0, 200.0];

    for (name, got) in [
        ("DefaultPolicy", f32x8::new(x).compound(f32x8::new(n)).into_array()),
        (
            "Precision",
            f32x8::new(x).compound_p::<Precision>(f32x8::new(n)).into_array(),
        ),
    ] {
        for i in 0..8 {
            let want = libm::powf(1.0 + x[i], n[i]);
            if !want.is_finite() {
                continue;
            }
            assert!(
                got[i].is_finite(),
                "{name}: compound({}, {}) = {}, want {want}",
                x[i],
                n[i],
                got[i]
            );
            let rel = ((got[i] as f64 - want as f64) / want as f64).abs();
            assert!(
                rel < 1e-4,
                "{name}: compound({}, {}) = {}, want {want}",
                x[i],
                n[i],
                got[i]
            );
        }
    }
}

/// `powf` with a SUBNORMAL base. Under `preserve_denormals` the base is a real, small,
/// positive number and `x^tiny` is 1.0, but the kernel classified it as zero and applied
/// the `0^negative = inf` rule instead. It also could not reduce a subnormal at all, since
/// there is no exponent field to split.
///
/// **Runs in both denormal modes.** A `#[cfg(feature = ...)]` on the whole test would make
/// it silently vanish from the default build, so the expectation switches instead of the
/// test. Under the default flush, a subnormal base genuinely IS zero by the time the
/// kernel sees it and `0^negative = inf` is correct.
fn powf_of_a_subnormal_base() {
    let b: [f32; 8] = [
        1.3754039e-39,
        7.6285623e-39,
        1.1431556e-38,
        1.0e-40,
        f32::from_bits(1),
        f32::MIN_POSITIVE,
        5.0e-39,
        9.0e-41,
    ];
    let e: [f32; 8] = [-1.3287e-16, -1.1e-35, -3.6e-25, -1.0e-20, -1.0e-20, -1.0e-10, 2.0, 0.5];

    for (name, got) in [
        ("DefaultPolicy", f32x8::new(b).powf(f32x8::new(e)).into_array()),
        (
            "Precision",
            f32x8::new(b).powf_p::<Precision>(f32x8::new(e)).into_array(),
        ),
    ] {
        for i in 0..8 {
            if cfg!(feature = "preserve_denormals") {
                let want = libm::powf(b[i], e[i]);
                let rel = if want == 0.0 {
                    got[i] as f64
                } else {
                    ((got[i] as f64 - want as f64) / want as f64).abs()
                };
                assert!(
                    got[i].is_finite() && rel < 1e-3,
                    "{name}: powf({}, {}) = {}, want {want} (preserve_denormals)",
                    b[i],
                    e[i],
                    got[i]
                );
            } else {
                // Flushed: the base is zero here, so a negative exponent is a pole and a
                // positive one gives zero. `MIN_POSITIVE` is normal and survives either way.
                let flushed_to_zero = b[i] < f32::MIN_POSITIVE;
                let want = libm::powf(if flushed_to_zero { 0.0 } else { b[i] }, e[i]);
                assert_eq!(
                    got[i].is_infinite(),
                    want.is_infinite(),
                    "{name}: powf({}, {}) = {}, want {want} (denormals flushed)",
                    b[i],
                    e[i],
                    got[i]
                );
            }
        }
    }
}

}

/// The public `exp_scaled::<SCALE>` surface, and the composite fallback behind it.
///
/// The kernel-level property (bit equality with `exp` after scaling back) is pinned in the
/// unit tests beside `exp_f_internal`/`exp_d_internal`. What this adds is the wiring: that
/// the trait method reaches those kernels rather than the default, that the default is
/// itself correct where `exp` is finite, and that the extra domain is reachable
/// from outside the crate.
mod exp_scaled {
    use thermite::Vector;
    use thermite::math::policy::policies::Precision;
    use thermite::prelude::*;

    type V = Vector<f64>;
    type W = Vector<f32>;

    #[test]
    fn the_public_surface_reaches_the_folded_kernel() {
        // e^x overflows f64 at 709.78, and e^x * 2^-32 does not until 731.96. Expected values
        // are 2^(x log2 e - 32), derived rather than read off the implementation.
        for &x in &[710.0f64, 720.0, 730.0] {
            let got = V::splat(x).exp_scaled_p::<Precision, 32>().extract::<0>();
            let want = (x * core::f64::consts::LOG2_E - 32.0).exp2();

            assert!(got.is_finite(), "exp_scaled::<32>({x}) = {got}; {want:e} is inside f64");
            assert!(
                ((got - want) / want).abs() < 1e-12,
                "exp_scaled::<32>({x}) = {got:e}, want {want:e}"
            );
        }

        // f32: e^x stops at 88.72, e^x * 2^-32 reaches 110.9.
        for &x in &[89.0f32, 100.0, 110.0] {
            let got = W::splat(x).exp_scaled_p::<Precision, 32>().extract::<0>();
            let want = (x as f64 * core::f64::consts::LOG2_E - 32.0).exp2() as f32;

            assert!(
                got.is_finite(),
                "exp_scaled f32::<32>({x}) = {got}; {want:e} is inside f32"
            );
            assert!(
                ((got - want) / want).abs() < 1e-5,
                "exp_scaled f32::<32>({x}) = {got:e}, want {want:e}"
            );
        }
    }

    /// The fast tiers' domain SLIDES with the shift. It does not stay centred on zero.
    ///
    /// Those tiers build the result with a single `pow2n`, which can only place an exponent
    /// in `[-1023, 1023]` (f64) / `[-127, 127]` (f32). `exp_scaled::<S>` subtracts `S` from
    /// that exponent, so the reachable arguments are `[-B + S ln 2, B + S ln 2]` - both ends
    /// moved by the same amount. Gating on `|x| <= B + S ln 2` instead got both ends wrong at
    /// once, and in opposite directions, which these two cases pin.
    ///
    /// The policy is any with `precision <= Medium` and `check_overflow` set, and
    /// `MediumPrecision<Precision>` is just a short way to spell one. The named tiers are
    /// presets, not the policy set. A user policy is free to name any point in
    /// `PolicyParameters`, so every point has to be correct.
    #[test]
    fn the_fast_tier_window_slides_with_the_shift() {
        use core::f32::consts::LN_2 as LN_2_F;
        use core::f64::consts::LN_2;
        use thermite::math::policy::policies::MediumPrecision;

        type P = MediumPrecision<Precision>;

        // A NEGATIVE shift reaches FURTHER DOWN, and the answer there is an ordinary normal
        // number. `e^-712 * 2^8` is 2^-1019.2, which one `pow2n_d` places without trouble;
        // a gate fixed at `|x| > 703.9` would reject it and return zero for a finite value.
        {
            let got = V::splat(-712.0).exp_scaled_p::<P, -8>().extract::<0>();
            let want = (-712.0 + 8.0 * LN_2).exp(); // e^-712 * 2^8, formed without underflowing

            assert!(want.is_normal(), "the reference itself must be normal, got {want:e}");
            assert!(
                ((got - want) / want).abs() < 1e-12,
                "exp_scaled::<-8>(-712) = {got:e}, want {want:e}"
            );
        }

        // A POSITIVE shift reaches LESS FAR DOWN. `e^-710 * 2^-8` is 2^-1032.3, past what one
        // `pow2n_d` can form, so the tier gives it up, as it gives up every subnormal. What
        // it must not do is hand back the saturated `2^-1023`, 660x the true value, which is
        // what an unshifted gate produces by letting the argument through to the low clamp.
        {
            let got = V::splat(-710.0).exp_scaled_p::<P, 8>().extract::<0>();
            let want = (-710.0 - 8.0 * LN_2).exp(); // 2^-1032.3, a subnormal

            assert!(
                want > 0.0 && !want.is_normal(),
                "the reference is subnormal, got {want:e}"
            );
            assert!(got <= want, "exp_scaled::<8>(-710) = {got:e}, cannot exceed {want:e}");
        }

        // f32, the same two shapes. `e^-90 * 2^8` is 2.1e-37, normal.
        {
            let got = W::splat(-90.0).exp_scaled_p::<P, -8>().extract::<0>();
            let want = (-90.0 + 8.0 * LN_2_F).exp();

            assert!(want.is_normal(), "the reference itself must be normal, got {want:e}");
            assert!(
                ((got - want) / want).abs() < 1e-5,
                "exp_scaled f32::<-8>(-90) = {got:e}, want {want:e}"
            );
        }

        // And `e^-88 * 2^-8` is 2.4e-41, subnormal, where an unshifted gate returns 2^-127,
        // 2.4e5x it.
        {
            let got = W::splat(-88.0).exp_scaled_p::<P, 8>().extract::<0>();
            let want = (-88.0 - 8.0 * LN_2_F).exp();

            assert!(
                want > 0.0 && !want.is_normal(),
                "the reference is subnormal, got {want:e}"
            );
            assert!(
                got <= want,
                "exp_scaled f32::<8>(-88) = {got:e}, cannot exceed {want:e}"
            );
        }
    }

    /// A negative SCALE multiplies instead of dividing, and zero is the identity.
    #[test]
    fn the_shift_runs_both_ways() {
        let x = 1.0f64;
        let e = V::splat(x).exp_p::<Precision>().extract::<0>();

        assert_eq!(V::splat(x).exp_scaled_p::<Precision, 0>().extract::<0>(), e);
        assert_eq!(V::splat(x).exp_scaled_p::<Precision, 4>().extract::<0>() * 16.0, e);
        assert_eq!(V::splat(x).exp_scaled_p::<Precision, -4>().extract::<0>(), e * 16.0);
    }
}
