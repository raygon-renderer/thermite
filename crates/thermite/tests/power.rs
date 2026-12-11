//! `ExperimentalMath::power<K, M1>(y, shift)`: the power family as one kernel.
//!
//! Three things to establish, each derived from the design rather than observed:
//!
//! 1. A fixed base reproduces the shipped `exp` family to a couple of ulps. Same class of
//!    reduction (`y log2(base)` as two words, one `round`, a Taylor `2^f`), a different
//!    spelling, so agreement to 2 ulp is the bar, not bit equality.
//! 2. `shift` is exact: it is subtracted from the integer part of the exponent before the
//!    field is written, so `power(x, y, k)` is bit-identical to `powf(x, y) * 2^-k` wherever
//!    the latter stays in range, and finite where `x^y` alone leaves the format.
//! 3. `M1` does not cancel: on the lanes where `y log2 x` rounds to zero the answer comes
//!    from the polynomial without its leading 1.
#![cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "wasm32", feature = "wasm"),
    target_arch = "aarch64"
))]

use thermite::Vector;
use thermite::math::ExperimentalMathWithPolicy as _;
use thermite::math::base::{Base2, Base10, BaseE, Dynamic, Fixed, OnePlus};
use thermite::math::policy::policies::{Performance, Precision};
use thermite::prelude::*;

type V = Vector<f64>;
type W = Vector<f32>;

fn ulps64(got: f64, want: f64) -> f64 {
    let ulp = f64::from_bits(want.abs().to_bits() + 1) - want.abs();
    (got - want).abs() / ulp
}

fn ulps32(got: f32, want: f32) -> f64 {
    let ulp = f32::from_bits(want.abs().to_bits() + 1) - want.abs();
    ((got - want).abs() / ulp) as f64
}

const YS64: [f64; 14] = [
    0.0, 1e-8, 0.5, 1.0, -1.0, 10.0, -10.0, 100.0, -100.0, 300.0, -300.0, 700.0, -700.0, -740.0,
];
const YS32: [f32; 9] = [0.0, 1e-6, 0.5, 1.0, -1.0, 10.0, -10.0, 80.0, -80.0];

#[test]
fn fixed_bases_agree_with_the_exp_family() {
    for &y in &YS64 {
        let v = V::splat(y);
        let z = V::ZERO;
        let rows = [
            (
                "exp",
                z.power_p::<Precision, Fixed<BaseE>, false>(v, z).extract::<0>(),
                v.exp_p::<Precision>().extract::<0>(),
            ),
            (
                "exp2",
                z.power_p::<Precision, Fixed<Base2>, false>(v, z).extract::<0>(),
                v.exp2_p::<Precision>().extract::<0>(),
            ),
            (
                "exp10",
                z.power_p::<Precision, Fixed<Base10>, false>(v * V::splat(0.4), z)
                    .extract::<0>(),
                (v * V::splat(0.4)).exp10_p::<Precision>().extract::<0>(),
            ),
            (
                "exp_m1",
                z.power_p::<Precision, Fixed<BaseE>, true>(v, z).extract::<0>(),
                v.exp_m1_p::<Precision>().extract::<0>(),
            ),
        ];
        for (name, got, want) in rows {
            // The power kernel flushes results below the normal range (as `powf` does:
            // one exponent field, no two-scale reconstruction), while `exp` reaches the
            // subnormals. Not a claim this kernel makes, so those rows are skipped.
            if want.is_finite() && want.abs() < f64::MIN_POSITIVE {
                continue;
            }
            if want.is_finite() && want != 0.0 {
                let u = ulps64(got, want);
                assert!(
                    u <= 2.0,
                    "power::<Fixed> vs {name} at y = {y}: {got:e} vs {want:e}, {u:.2} ulp"
                );
            } else {
                assert_eq!(got.to_bits(), want.to_bits(), "power::<Fixed> vs {name} at y = {y}");
            }
        }
    }

    for &y in &YS32 {
        let v = W::splat(y);
        let z = W::ZERO;
        let got = z.power_p::<Precision, Fixed<BaseE>, false>(v, z).extract::<0>();
        let want = v.exp_p::<Precision>().extract::<0>();
        let u = ulps32(got, want);
        assert!(
            u <= 2.0,
            "power::<Fixed<BaseE>> f32 at y = {y}: {got:e} vs {want:e}, {u:.2} ulp"
        );
    }
}

/// The shipped `exp` family runs on `power::<Fixed<B>>`. Against libm's (correctly
/// rounded to within an ulp) exponentials over a sweep of the domain: two ~half-ulp
/// implementations can differ by 2 ulp, so 2 is the bar, and the print is the record.
#[test]
fn exp_family_on_power_against_libm() {
    let mut worst = [(0.0f64, 0.0f64); 5];
    let mut worst_vals = [(0.0f64, 0.0f64); 5];
    let mut x = -740.0f64;
    while x < 709.7 {
        let v = V::splat(x);
        let rows = [
            (v.exp_p::<Precision>().extract::<0>(), libm::exp(x)),
            (v.exp_m1_p::<Precision>().extract::<0>(), libm::expm1(x)),
            (v.exp2_p::<Precision>().extract::<0>(), libm::exp2(x * 1.4)),
            (v.exp10_p::<Precision>().extract::<0>(), libm::exp10(x * 0.41)),
            (v.exph_p::<Precision>().extract::<0>(), libm::exp(x) * 0.5),
        ];
        // exp2/exp10 rows use their own scaled arguments, so recompute `got` for them.
        let rows = [
            rows[0],
            rows[1],
            (V::splat(x * 1.4).exp2_p::<Precision>().extract::<0>(), rows[2].1),
            (V::splat(x * 0.41).exp10_p::<Precision>().extract::<0>(), rows[3].1),
            rows[4],
        ];
        for (i, &(got, want)) in rows.iter().enumerate() {
            if want.is_finite() && want.abs() >= f64::MIN_POSITIVE && want != 0.0 {
                let u = ulps64(got, want);
                if u > worst[i].0 {
                    worst[i] = (u, x);
                    worst_vals[i] = (got, want);
                }
            } else if want.is_finite() && want != 0.0 {
                // Subnormal: the answer has fewer bits than the format, so an ulp of the
                // subnormal is the whole claim (the two-scale reconstruction reaches here,
                // where a single-scale form flushes).
                let d = (got - want).abs();
                assert!(
                    d <= f64::from_bits(2),
                    "row {i} at x = {x}: subnormal {got:e} vs {want:e}"
                );
            } else {
                assert_eq!(got.to_bits(), want.to_bits(), "row {i} at x = {x}: {got:e} vs {want:e}");
            }
        }
        x += 0.0917;
    }
    println!(
        "f64 vs libm: exp {:.2} ulp at {}; expm1 {:.2} at {}; exp2 {:.2} at {}; exp10 {:.2} at {}; exph {:.2} at {}",
        worst[0].0,
        worst[0].1,
        worst[1].0,
        worst[1].1,
        worst[2].0,
        worst[2].1,
        worst[3].0,
        worst[3].1,
        worst[4].0,
        worst[4].1
    );
    for (i, w) in worst.iter().enumerate() {
        println!("  row {i}: got {:e} want {:e}", worst_vals[i].0, worst_vals[i].1);
        // libm's `exp10` is `pow(10, x)` and is itself off: on the worst row mpmath gives
        // 1.0702025956057968(99)e-11, which this kernel returns, and libm is 3 ulp
        // away. 4 for that row, 2 for the others.
        let bar = if i == 3 { 4.0 } else { 2.0 };
        assert!(w.0 <= bar, "f64 exp family row {i}: {:.2} ulp at x = {}", w.0, w.1);
    }

    let mut worst32 = [(0.0f64, 0.0f32); 3];
    let mut x = -87.0f32;
    while x < 88.7 {
        let v = W::splat(x);
        let rows = [
            (v.exp_p::<Precision>().extract::<0>(), libm::expf(x)),
            (v.exp_m1_p::<Precision>().extract::<0>(), libm::expm1f(x)),
            (
                W::splat(x * 1.4).exp2_p::<Precision>().extract::<0>(),
                libm::exp2f(x * 1.4),
            ),
        ];
        for (i, &(got, want)) in rows.iter().enumerate() {
            if want.is_finite() && want.abs() >= f32::MIN_POSITIVE && want != 0.0 {
                let u = ulps32(got, want);
                if u > worst32[i].0 {
                    worst32[i] = (u, x);
                }
            }
        }
        x += 0.0317;
    }
    println!(
        "f32 vs libm: exp {:.2} ulp at {}; expm1 {:.2} at {}; exp2 {:.2} at {}",
        worst32[0].0, worst32[0].1, worst32[1].0, worst32[1].1, worst32[2].0, worst32[2].1
    );
    for (i, w) in worst32.iter().enumerate() {
        assert!(w.0 <= 2.0, "f32 exp family row {i}: {:.2} ulp at x = {}", w.0, w.1);
    }
}

#[test]
fn shift_is_exact_and_widens_the_range() {
    let cases = [
        (3.0_f64, 4.5_f64),
        (0.37, -20.0),
        (1.0001, 1234.0),
        (1e3, 12.5),
        (2.0, -1000.0),
    ];
    for &(x, y) in &cases {
        for &k in &[-3.0_f64, 0.0, 5.0, 40.0, -200.0] {
            let plain = V::splat(x).powf_p::<Precision>(V::splat(y)).extract::<0>();
            let scaled = plain * (-k).exp2();
            if !scaled.is_finite() || scaled == 0.0 || scaled.abs() < f64::MIN_POSITIVE {
                continue;
            }
            let got = V::splat(x)
                .power_p::<Precision, Dynamic, false>(V::splat(y), V::splat(k))
                .extract::<0>();
            assert_eq!(got.to_bits(), scaled.to_bits(), "power({x}, {y}, {k}) vs powf * 2^-k");
        }
    }

    // x^y alone overflows (1e400) and underflows (1e-400). The shifted forms are finite and
    // right: `exp2(y log2 x - k)` in the wider domain is the reference, with the log's own
    // rounding as the tolerance (`|y log2 x| * eps` relative).
    for &(x, y, k) in &[
        (1e200_f64, 2.0_f64, 1400.0_f64),
        (1e-200, 2.0, -1400.0),
        (10.0, 400.0, 1500.0),
    ] {
        let got = V::splat(x)
            .power_p::<Precision, Dynamic, false>(V::splat(y), V::splat(k))
            .extract::<0>();
        let want = (y * x.log2() - k).exp2();
        assert!(got.is_finite() && got > 0.0, "power({x}, {y}, {k}) = {got:e}");
        let tol = 4.0 * (y * x.log2()).abs() * f64::EPSILON;
        assert!(
            ((got - want) / want).abs() < tol,
            "power({x}, {y}, {k}) = {got:e}, want {want:e}"
        );
    }

    // The composite default takes the same contract through its fallback: a Performance
    // policy on the f32 kernel's fast tier still shifts exactly.
    let got = W::splat(3.0)
        .power_p::<Performance, Dynamic, false>(W::splat(4.5), W::splat(5.0))
        .extract::<0>();
    let plain = W::splat(3.0).powf_p::<Performance>(W::splat(4.5)).extract::<0>();
    assert_eq!(got.to_bits(), (plain / 32.0).to_bits());
}

#[test]
fn m1_does_not_cancel() {
    // `x^y - 1` where the answer is tiny. The reference is `expm1(y ln x)` with `ln x`
    // taken as `ln_1p(x - 1)` (exact subtraction), a different formula that does not cancel
    // either. Agreement to 4 ulp is the bar (the reference's own `ln_1p` rounding times
    // `|y ln x|`, small here).
    for &(x, y) in &[
        (1.0000000001_f64, 3.0_f64),
        (0.99999999, 7.0),
        (1.5, 1e-12),
        (2.0, -1e-9),
        (1.0 + 1e-15, 1e5),
    ] {
        let got = V::splat(x).powf_m1_p::<Precision>(V::splat(y)).extract::<0>();
        let want = libm::expm1(y * libm::log1p(x - 1.0));
        let u = ulps64(got, want);
        assert!(u <= 4.0, "powf_m1({x}, {y}) = {got:e}, want {want:e}, {u:.2} ulp");

        // And the same through the kernel directly.
        let direct = V::splat(x)
            .power_p::<Precision, Dynamic, true>(V::splat(y), V::ZERO)
            .extract::<0>();
        assert_eq!(direct.to_bits(), got.to_bits());
    }

    // `compound_m1` is `OnePlus` with `M1`: `x` is kept to its last bit through `1 + x`.
    for &(x, n) in &[(1e-18_f64, 3.0_f64), (-1e-12, 250.0), (0.5, 1e-18), (1e-3, 1e4)] {
        let got = V::splat(x).compound_m1_p::<Precision>(V::splat(n)).extract::<0>();
        let want = libm::expm1(n * libm::log1p(x));
        let u = ulps64(got, want);
        assert!(u <= 4.0, "compound_m1({x}, {n}) = {got:e}, want {want:e}, {u:.2} ulp");
        let direct = V::splat(x)
            .power_p::<Precision, OnePlus, true>(V::splat(n), V::ZERO)
            .extract::<0>();
        assert_eq!(direct.to_bits(), got.to_bits());
    }

    // Away from zero the answer is `x^y - 1` with no cancellation to avoid: it must still
    // agree with the plain power to the last bit or so.
    for &(x, y) in &[(3.0_f64, 4.5_f64), (0.37, -20.0), (10.0, 10.0)] {
        let got = V::splat(x).powf_m1_p::<Precision>(V::splat(y)).extract::<0>();
        let want = V::splat(x).powf_p::<Precision>(V::splat(y)).extract::<0>() - 1.0;
        assert!(ulps64(got, want) <= 1.0, "powf_m1({x}, {y}) = {got:e}, want {want:e}");
    }
}

/// A negative base: the IEEE `pow` rules. An odd integer exponent keeps the sign, an even
/// one drops it, a non-integer one is NaN, and `|y| >= 2^53` is always even. Rows are the
/// rules, not the kernel, and the f32 rows are the same with `2^24`.
#[test]
fn negative_base_integer_exponents() {
    let rows64: [(f64, f64, f64); 9] = [
        (-2.0, 3.0, -8.0),
        (-2.0, 2.0, 4.0),
        (-2.0, -3.0, -0.125),
        (-0.5, -3.0, -8.0),
        (-2.0, 0.0, 1.0),
        (-2.0, 1.0, -2.0),
        (-1.0, 9007199254740992.0, 1.0),  // 2^53: even
        (-1.0, 9007199254740991.0, -1.0), // 2^53 - 1: odd
        (-1.0, 1e300, 1.0),
    ];
    for (x, y, want) in rows64 {
        for (name, got) in [
            ("powf", V::splat(x).powf_p::<Precision>(V::splat(y)).extract::<0>()),
            (
                "power",
                V::splat(x)
                    .power_p::<Precision, Dynamic, false>(V::splat(y), V::ZERO)
                    .extract::<0>(),
            ),
            (
                "powf/Performance",
                V::splat(x).powf_p::<Performance>(V::splat(y)).extract::<0>(),
            ),
        ] {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "f64 {name}({x}, {y}) = {got}, want {want}"
            );
        }
    }
    assert!(
        V::splat(-2.0)
            .powf_p::<Precision>(V::splat(0.5))
            .extract::<0>()
            .is_nan(),
        "f64 (-2)^0.5"
    );

    let rows32: [(f32, f32, f32); 8] = [
        (-2.0, 3.0, -8.0),
        (-2.0, 2.0, 4.0),
        (-2.0, -3.0, -0.125),
        (-0.5, -3.0, -8.0),
        (-2.0, 0.0, 1.0),
        (-1.0, 16777216.0, 1.0),  // 2^24: even
        (-1.0, 16777215.0, -1.0), // 2^24 - 1: odd
        (-1.0, 1e30, 1.0),
    ];
    for (x, y, want) in rows32 {
        for (name, got) in [
            ("powf", W::splat(x).powf_p::<Precision>(W::splat(y)).extract::<0>()),
            (
                "power",
                W::splat(x)
                    .power_p::<Precision, Dynamic, false>(W::splat(y), W::ZERO)
                    .extract::<0>(),
            ),
        ] {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "f32 {name}({x}, {y}) = {got}, want {want}"
            );
        }
    }
    assert!(
        W::splat(-2.0)
            .powf_p::<Precision>(W::splat(0.5))
            .extract::<0>()
            .is_nan(),
        "f32 (-2)^0.5"
    );
}

/// The fixed-base special cases, from the IEEE-754 `exp` rules rather than the general
/// power tail: `b^+inf = inf`, `b^-inf = 0` (`-1` for the `M1` forms), NaN propagates,
/// and a finite argument whose `y log2 b` overflows the format is the same as infinity.
/// The `Fixed` kinds have their own short tail for these, so every row is
/// checked through every entry point, both formats.
#[test]
fn fixed_base_special_values() {
    let inf = f64::INFINITY;
    // (y, exp, exp_m1, exp2, exp10, exph)
    let rows64: [(f64, f64, f64, f64, f64, f64); 6] = [
        (inf, inf, inf, inf, inf, inf),
        (-inf, 0.0, -1.0, 0.0, 0.0, 0.0),
        (1.5e308, inf, inf, inf, inf, inf),
        (-1.5e308, 0.0, -1.0, 0.0, 0.0, 0.0),
        (0.0, 1.0, 0.0, 1.0, 1.0, 0.5),
        (-0.0, 1.0, -0.0, 1.0, 1.0, 0.5),
    ];
    for (y, e, em1, e2, e10, eh) in rows64 {
        let v = V::splat(y);
        let got = [
            ("exp", v.exp_p::<Precision>().extract::<0>(), e),
            ("exp_m1", v.exp_m1_p::<Precision>().extract::<0>(), em1),
            ("exp2", v.exp2_p::<Precision>().extract::<0>(), e2),
            ("exp10", v.exp10_p::<Precision>().extract::<0>(), e10),
            ("exph", v.exph_p::<Precision>().extract::<0>(), eh),
            ("exp/Performance", v.exp_p::<Performance>().extract::<0>(), e),
            ("exp2/Performance", v.exp2_p::<Performance>().extract::<0>(), e2),
        ];
        for (name, got, want) in got {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "f64 {name}({y:e}) = {got:e}, want {want:e}"
            );
        }
    }
    for name_got in [
        ("exp", V::NAN.exp_p::<Precision>()),
        ("exp_m1", V::NAN.exp_m1_p::<Precision>()),
        ("exp2", V::NAN.exp2_p::<Precision>()),
        ("exph", V::NAN.exph_p::<Precision>()),
    ] {
        assert!(name_got.1.extract::<0>().is_nan(), "f64 {}(NaN) is not NaN", name_got.0);
    }

    let inf = f32::INFINITY;
    let rows32: [(f32, f32, f32, f32, f32, f32); 6] = [
        (inf, inf, inf, inf, inf, inf),
        (-inf, 0.0, -1.0, 0.0, 0.0, 0.0),
        (3e38, inf, inf, inf, inf, inf),
        (-3e38, 0.0, -1.0, 0.0, 0.0, 0.0),
        (0.0, 1.0, 0.0, 1.0, 1.0, 0.5),
        (-0.0, 1.0, -0.0, 1.0, 1.0, 0.5),
    ];
    for (y, e, em1, e2, e10, eh) in rows32 {
        let v = W::splat(y);
        let got = [
            ("exp", v.exp_p::<Precision>().extract::<0>(), e),
            ("exp_m1", v.exp_m1_p::<Precision>().extract::<0>(), em1),
            ("exp2", v.exp2_p::<Precision>().extract::<0>(), e2),
            ("exp10", v.exp10_p::<Precision>().extract::<0>(), e10),
            ("exph", v.exph_p::<Precision>().extract::<0>(), eh),
        ];
        for (name, got, want) in got {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "f32 {name}({y:e}) = {got:e}, want {want:e}"
            );
        }
    }
    for name_got in [
        ("exp", W::NAN.exp_p::<Precision>()),
        ("exp_m1", W::NAN.exp_m1_p::<Precision>()),
        ("exp2", W::NAN.exp2_p::<Precision>()),
    ] {
        assert!(name_got.1.extract::<0>().is_nan(), "f32 {}(NaN) is not NaN", name_got.0);
    }
}
