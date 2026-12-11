//! Range and lane-independence gates for the Airy functions.
//!
//! Two failure modes that produce a wrong _kind_ of answer rather than an inaccurate one,
//! and that no accuracy-graded test would catch:
//!
//! - a NaN on one lane of a float32 packet that depends on the _other_ lanes' values, from an
//!   unmasked accumulator in the `K` continued fraction (`cf2_ik`),
//! - `Bi` returning infinity from `x = 104.263` where the function itself does not overflow
//!   until 104.436, because the intermediate `e^{zeta}` overflows and the prefactor that
//!   would bring it back is below 1.
#![cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "wasm32", feature = "wasm"),
    target_arch = "aarch64"
))]

use thermite::Vector;
use thermite::math::policy::policies::{HighPerformance, Performance, Precision, UltraPerformance};
use thermite::prelude::*;
use thermite_special::SpecialMathWithPolicy;

include!("common/wide.rs");

/// A mid-range companion lane holds `cf2_ik` open long past the point the large lane
/// converged. Unmasked, the large lane's `s` accumulator (the divisor of the result) keeps
/// taking `inf * 0` from a factorially growing `cc` against an underflowed `delta`. The band
/// is narrow on both axes, so the values here are the measured ones: the companion near
/// `2.61` is the slowest-converging arm, and `805.8` is past the `x` where `delta` reaches a
/// hard zero.
///
/// It shows in float32 only (`cc` needs about twice the iterations to leave float64's
/// range), so this asserts on the narrow format and checks the wide one for company.
#[test]
fn a_companion_lane_cannot_reach_another_lanes_result() {
    const TARGET: f32 = 805.801;
    const COMPANION: f32 = 2.612465;

    // The same input alone: the value every packet below has to reproduce.
    let alone = <Vector<f32>>::splat(TARGET).airy_all_p::<Precision, true>();
    let want = [
        alone.0.extract::<0>(),
        alone.1.extract::<0>(),
        alone.2.extract::<0>(),
        alone.3.extract::<0>(),
    ];

    assert!(
        want.iter().all(|v| v.is_finite()),
        "the lone lane is the reference: {want:?}"
    );

    let mut x = f32x8::splat(1.0);
    x = x.insert::<3>(TARGET);
    x = x.insert::<1>(COMPANION);

    let got = x.airy_all_p::<Precision, true>();
    let got = [
        got.0.extract::<3>(),
        got.1.extract::<3>(),
        got.2.extract::<3>(),
        got.3.extract::<3>(),
    ];

    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(
            g.is_finite(),
            "output {i} at x = {TARGET} went non-finite ({g}) next to a companion lane at {COMPANION}"
        );
        let err = ((g - w) / w).abs();
        assert!(
            err < 1e-5,
            "output {i}: packet gave {g}, lone lane gave {w} (rel {err:.3e})"
        );
    }
}

/// The same shape, swept: every companion in the band that was reported to trigger it, against
/// every target past the threshold, on all four outputs and both scalings.
#[test]
fn no_companion_value_disturbs_a_large_lane() {
    let companions: [f32; 7] = [-2.5, 2.15, 2.3, 2.5, 2.612465, 2.7, 2.76];
    let targets: [f32; 5] = [675.9, 700.0, 805.801, 2000.0, 1e4];

    for &t in &targets {
        let alone = <Vector<f32>>::splat(t).airy_all_p::<Precision, true>();
        let want = alone.0.extract::<0>();

        for &c in &companions {
            let mut x = f32x8::splat(1.0);
            x = x.insert::<3>(t);
            x = x.insert::<1>(c);

            let (ai, aip, bi, bip) = x.airy_all_p::<Precision, true>();

            for (name, v) in [("ai", ai), ("aip", aip), ("bi", bi), ("bip", bip)] {
                let g = v.extract::<3>();
                assert!(g.is_finite(), "{name}(x = {t}) = {g} with a companion lane at {c}");
            }

            let g = ai.extract::<3>();
            let err = ((g - want) / want).abs();
            assert!(
                err < 1e-5,
                "ai(x = {t}) = {g} with companion {c}, alone {want} (rel {err:.3e})"
            );
        }
    }
}

/// `Bi(x) ~ e^{zeta} / (sqrt(pi) x^{1/4})` with a prefactor near 0.18 at the top of the range,
/// so `e^{zeta}` reaches DBL_MAX at x = 104.263 while `Bi` itself stays finite to 104.436.
/// Forming the exponential whole loses that whole strip to infinity.
#[test]
fn bi_stays_finite_to_its_own_overflow_point() {
    type V = Vector<f64>;

    // The strip a whole exponential returns inf across. `Bi'` is deliberately not asserted here:
    // its prefactor is `x^{1/4}/sqrt(pi)`, which is _above_ 1 (1.80 at x = 104), so `Bi'`
    // overflows at x = 104.20, before `e^{zeta}` does, and before `Bi` does. That
    // overflow is real and must stay there.
    for &x in &[104.27, 104.3, 104.35, 104.4, 104.43] {
        let (_, _, bi, _) = V::splat(x).airy_all_p::<Precision, false>();
        let bi = bi.extract::<0>();

        assert!(bi.is_finite(), "Bi({x}) = {bi}, but the true value is inside f64");
        assert!(bi > 0.0 && bi < f64::MAX);
    }

    // And it must still overflow where the function actually does (x = 104.4362).
    let (_, _, bi, _) = V::splat(105.0).airy_all_p::<Precision, false>();
    assert!(bi.extract::<0>().is_infinite(), "Bi(105) should overflow");

    // `Bi'` keeps its own, earlier boundary rather than inheriting `Bi`'s.
    let (_, _, _, bip) = V::splat(104.1).airy_all_p::<Precision, false>();
    assert!(bip.extract::<0>().is_finite(), "Bi'(104.1) is inside f64");
    let (_, _, _, bip) = V::splat(104.3).airy_all_p::<Precision, false>();
    assert!(bip.extract::<0>().is_infinite(), "Bi'(104.3) overflows f64");
}

/// The halved exponential must not have moved the answer. Checked against the scaled twin,
/// which forms no exponential at all: `Bi = e^{zeta} * Bi_scaled`.
#[test]
fn the_halved_exponential_agrees_with_the_scaled_form() {
    type V = Vector<f64>;

    for &x in &[1.0f64, 5.0, 20.0, 50.0, 90.0, 100.0, 104.0] {
        let zeta = 2.0 / 3.0 * x * x.sqrt();

        let (_, _, bi, bip) = V::splat(x).airy_all_p::<Precision, false>();
        let (_, _, bis, bips) = V::splat(x).airy_all_p::<Precision, true>();

        // The reconstruction itself costs the exponential's own zeta*eps/2, the very cost the
        // scaled form exists to avoid, so this is a gate on the split and not on accuracy.
        let tol = 8.0 * zeta * f64::EPSILON + 1e-13;

        for (name, unscaled, scaled) in [("Bi", bi, bis), ("Bi'", bip, bips)] {
            let want = scaled.extract::<0>() * zeta.exp();
            let got = unscaled.extract::<0>();
            let err = ((got - want) / want).abs();
            assert!(
                err < tol,
                "{name}({x}): {got} vs {want} reconstructed (rel {err:.3e}, tol {tol:.3e})"
            );
        }
    }
}

/// The lane-independence property at every tier, since `cf2_ik` is not policy-gated.
#[test]
fn lane_independence_holds_at_every_tier() {
    macro_rules! tier {
        ($p:ty) => {{
            let alone = <Vector<f32>>::splat(805.801).airy_all_p::<$p, true>().0.extract::<0>();

            let mut x = f32x8::splat(1.0);
            x = x.insert::<3>(805.801);
            x = x.insert::<1>(2.612465);

            let got = x.airy_all_p::<$p, true>().0.extract::<3>();
            assert!(got.is_finite(), "{}: {got}", stringify!($p));
            assert!(
                ((got - alone) / alone).abs() < 1e-4,
                "{}: packet {got}, alone {alone}",
                stringify!($p)
            );
        }};
    }

    tier!(UltraPerformance);
    tier!(HighPerformance);
    tier!(Performance);
    tier!(Precision);
}
