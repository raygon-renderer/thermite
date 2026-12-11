//! `ExperimentalMath::logarithm<K, M1>(y)`: the log to the base a power kind names.
//!
//! Derived expectations only:
//! 1. `log2(2^k) == k` exactly for every representable `k`: the integer part of `log2`
//!    comes off the exponent field, so nothing can round it.
//! 2. Against libm: `log2` within 1 ulp (`k` exact, `f` rounded once, the sum rounded
//!    once), `ln`/`log10` within 2 (the two-word factor adds one rounding at most).
//! 3. The dynamic kinds are `log2(y) / log2(base)`, so they agree with libm's quotient to a
//!    few ulp, and `M1` is `log_base(1 + y)` without cancellation.
//! 4. The log's special values: `0 -> -inf`, negative and NaN `-> NaN`, `inf -> inf`.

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

fn log2_64(y: f64) -> f64 {
    V::ZERO
        .logarithm_p::<Precision, Fixed<Base2>, false>(V::splat(y))
        .extract::<0>()
}

/// `Precision` pinned to `FlushToZero`: the default behavior differs by target and
/// feature (`Ignore` on aarch64/wasm, `Preserve` under `preserve_denormals`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Flush;

impl thermite::math::policy::Policy for Flush {
    const POLICY: thermite::math::policy::PolicyParameters = thermite::math::policy::PolicyParameters {
        denormal_behavior: thermite::math::policy::DenormalBehavior::FlushToZero,
        ..<Precision as thermite::math::policy::Policy>::POLICY
    };
}

#[test]
fn log2_of_a_power_of_two_is_exact() {
    use thermite::math::policy::policies::PreserveDenormals;
    type Keep = PreserveDenormals<Precision>;

    // The normal range under a flushing policy, the whole range with denormals kept.
    // A subnormal under a flushing policy is a zero, and its log is `-inf`.
    for k in -1074..=1023 {
        let y = (k as f64).exp2();
        let got = V::ZERO
            .logarithm_p::<Keep, Fixed<Base2>, false>(V::splat(y))
            .extract::<0>();
        assert_eq!(
            got.to_bits(),
            (k as f64).to_bits(),
            "log2(2^{k}) = {got}, denormals kept"
        );
        let got = V::ZERO
            .logarithm_p::<Flush, Fixed<Base2>, false>(V::splat(y))
            .extract::<0>();
        let want = if k < -1022 { f64::NEG_INFINITY } else { k as f64 };
        assert_eq!(got.to_bits(), want.to_bits(), "log2(2^{k}) = {got}, flushing");
    }
    for k in -149..=127 {
        let y = (k as f32).exp2();
        let got = W::ZERO
            .logarithm_p::<Keep, Fixed<Base2>, false>(W::splat(y))
            .extract::<0>();
        assert_eq!(
            got.to_bits(),
            (k as f32).to_bits(),
            "f32 log2(2^{k}) = {got}, denormals kept"
        );
        let got = W::ZERO
            .logarithm_p::<Flush, Fixed<Base2>, false>(W::splat(y))
            .extract::<0>();
        let want = if k < -126 { f32::NEG_INFINITY } else { k as f32 };
        assert_eq!(got.to_bits(), want.to_bits(), "f32 log2(2^{k}) = {got}, flushing");
    }
}

#[test]
fn fixed_bases_against_libm() {
    // A sweep off the binary lattice, both sides of 1, subnormals excluded.
    let mut worst = [0.0f64; 3];
    let mut worst_at = [0.0f64; 3];
    let mut worst_old = [0.0f64; 3];
    let mut i = 0;
    while i < 4000 {
        let t = (i as f64 - 2000.0) / 37.0;
        let y = t.exp() * 1.0000001234;
        let v = V::splat(y);

        let got = [
            V::ZERO.logarithm_p::<Precision, Fixed<Base2>, false>(v).extract::<0>(),
            V::ZERO.logarithm_p::<Precision, Fixed<BaseE>, false>(v).extract::<0>(),
            V::ZERO.logarithm_p::<Precision, Fixed<Base10>, false>(v).extract::<0>(),
        ];
        let old = [
            v.log2_p::<Precision>().extract::<0>(),
            v.ln_p::<Precision>().extract::<0>(),
            v.log10_p::<Precision>().extract::<0>(),
        ];
        let want = [libm::log2(y), libm::log(y), libm::log10(y)];
        let bars = [1.0, 2.0, 2.0];
        let names = ["log2", "ln", "log10"];
        for j in 0..3 {
            let u = ulps64(got[j], want[j]);
            if u > worst[j] {
                worst[j] = u;
                worst_at[j] = y;
            }
            worst_old[j] = worst_old[j].max(ulps64(old[j], want[j]));
            assert!(
                u <= bars[j],
                "{}({y:e}) = {:e}, libm {:e}, {u:.2} ulp",
                names[j],
                got[j],
                want[j]
            );
        }
        i += 1;
    }
    println!(
        "f64 logarithm vs libm, worst ulp: log2 {:.2} at {:e}, ln {:.2} at {:e}, log10 {:.2} at {:e} (shipped: {:.2}, {:.2}, {:.2})",
        worst[0], worst_at[0], worst[1], worst_at[1], worst[2], worst_at[2], worst_old[0], worst_old[1], worst_old[2]
    );

    let mut i = 0;
    while i < 2000 {
        let t = (i as f32 - 1000.0) / 13.0;
        let y = t.exp() * 1.000123;
        let v = W::splat(y);
        let got = [
            W::ZERO.logarithm_p::<Precision, Fixed<Base2>, false>(v).extract::<0>(),
            W::ZERO.logarithm_p::<Precision, Fixed<BaseE>, false>(v).extract::<0>(),
            W::ZERO.logarithm_p::<Precision, Fixed<Base10>, false>(v).extract::<0>(),
        ];
        let want = [libm::log2f(y), libm::logf(y), libm::log10f(y)];
        let names = ["log2", "ln", "log10"];
        for j in 0..3 {
            let u = ulps32(got[j], want[j]);
            assert!(
                u <= 2.0,
                "f32 {}({y:e}) = {:e}, libm {:e}, {u:.2} ulp",
                names[j],
                got[j],
                want[j]
            );
        }
        i += 1;
    }
}

#[test]
fn dynamic_kinds_are_the_quotient_of_logs() {
    for &(x, y) in &[
        (2.0_f64, 1024.0_f64),
        (10.0, 1e-7),
        (0.5, 3.0),
        (7.3, 0.011),
        (1.0000001, 2.5),
    ] {
        let got = V::splat(x)
            .logarithm_p::<Precision, Dynamic, false>(V::splat(y))
            .extract::<0>();
        let want = libm::log(y) / libm::log(x);
        assert!(ulps64(got, want) <= 4.0, "log_{x}({y}) = {got:e}, want {want:e}");
    }
    // `log_8(64) = 2`, `log_2(1024) = 10`: exact integer parts on both sides.
    assert_eq!(
        V::splat(8.0)
            .logarithm_p::<Precision, Dynamic, false>(V::splat(64.0))
            .extract::<0>(),
        2.0
    );
    assert_eq!(
        V::splat(2.0)
            .logarithm_p::<Precision, Dynamic, false>(V::splat(1024.0))
            .extract::<0>(),
        10.0
    );

    // `OnePlus`: the base is `1 + x` to its last bit.
    for &(x, y) in &[(1e-12_f64, 5.0_f64), (0.5, 100.0), (-0.25, 0.01)] {
        let got = V::splat(x)
            .logarithm_p::<Precision, OnePlus, false>(V::splat(y))
            .extract::<0>();
        let want = libm::log(y) / libm::log1p(x);
        assert!(ulps64(got, want) <= 4.0, "log_(1+{x})({y}) = {got:e}, want {want:e}");
    }
}

#[test]
fn m1_does_not_cancel() {
    for &y in &[1e-15_f64, -3e-12, 1e-9, 2e-6, 0.3, -0.5] {
        let v = V::splat(y);
        let l2 = V::ZERO.logarithm_p::<Precision, Fixed<Base2>, true>(v).extract::<0>();
        let ln = V::ZERO.logarithm_p::<Precision, Fixed<BaseE>, true>(v).extract::<0>();
        let l10 = V::ZERO.logarithm_p::<Precision, Fixed<Base10>, true>(v).extract::<0>();
        let want_ln = libm::log1p(y);
        assert!(
            ulps64(l2, want_ln * core::f64::consts::LOG2_E) <= 2.0,
            "log2(1 + {y:e}) = {l2:e}"
        );
        assert!(ulps64(ln, want_ln) <= 2.0, "ln(1 + {y:e}) = {ln:e}");
        assert!(
            ulps64(l10, want_ln * core::f64::consts::LOG10_E) <= 2.0,
            "log10(1 + {y:e}) = {l10:e}"
        );

        // The dynamic form of the same: `log_x(1 + y)`.
        let d = V::splat(3.0).logarithm_p::<Precision, Dynamic, true>(v).extract::<0>();
        assert!(ulps64(d, want_ln / libm::log(3.0)) <= 4.0, "log_3(1 + {y:e}) = {d:e}");
    }
}

/// `Const<N>`: every table base against libm's quotient, both directions, and the
/// `log_n` twins bit-identical to it.
#[test]
fn const_bases() {
    use thermite::math::base::Const;

    macro_rules! each_n {
        ($($n:literal),*) => {$(
            for &y in &[0.001_f64, 0.7, 1.0, 5.5, 1234.5, 1e10] {
                let v = V::splat(y);
                let got = V::ZERO.logarithm_p::<Precision, Fixed<Const<$n>>, false>(v).extract::<0>();
                let want = libm::log(y) / libm::log($n as f64);
                assert!(ulps64(got, want) <= 2.0, "log_{}({y}) = {got:e}, want {want:e}", $n);
                // The `log_n` twins ARE this, both spellings.
                assert_eq!(got.to_bits(), v.log_n_n_p::<Precision, $n>().extract::<0>().to_bits(), "log_n_n::<{}>({y})", $n);
                assert_eq!(got.to_bits(), v.log_n_p::<Precision>($n).extract::<0>().to_bits(), "log_n({}, {y})", $n);

                let x = y * 0.01;
                let got = V::ZERO.power_p::<Precision, Fixed<Const<$n>>, false>(V::splat(x), V::ZERO).extract::<0>();
                let want = libm::pow($n as f64, x);
                if want.is_finite() {
                    assert!(ulps64(got, want) <= 2.0, "{}^{x} = {got:e}, want {want:e}", $n);
                } else {
                    assert_eq!(got, want, "{}^{x}", $n);
                }
            }
            for &y in &[0.05_f32, 3.0, 700.0] {
                let v = W::splat(y);
                let got = W::ZERO.logarithm_p::<Precision, Fixed<Const<$n>>, false>(v).extract::<0>();
                let want = libm::logf(y) / libm::logf($n as f32);
                assert!(ulps32(got, want) <= 2.0, "f32 log_{}({y}) = {got:e}, want {want:e}", $n);
                assert_eq!(got.to_bits(), v.log_n_n_p::<Precision, $n>().extract::<0>().to_bits(), "f32 log_n_n::<{}>({y})", $n);
            }
        )*};
    }
    each_n!(2, 3, 4, 5, 7, 8, 10, 16, 17, 31, 32);

    // Exact where the mathematics is: integer powers of the base.
    assert_eq!(
        V::ZERO
            .logarithm_p::<Precision, Fixed<Const<8>>, false>(V::splat(64.0))
            .extract::<0>(),
        2.0,
        "log_8(64)"
    );
    assert_eq!(
        V::ZERO
            .logarithm_p::<Precision, Fixed<Const<4>>, false>(V::splat(1024.0))
            .extract::<0>(),
        5.0,
        "log_4(1024)"
    );
    assert_eq!(
        V::ZERO
            .logarithm_p::<Precision, Fixed<Const<16>>, false>(V::splat(0.0625))
            .extract::<0>(),
        -1.0,
        "log_16(1/16)"
    );
    assert_eq!(
        V::ZERO
            .power_p::<Precision, Fixed<Const<3>>, false>(V::splat(4.0), V::ZERO)
            .extract::<0>(),
        81.0,
        "3^4"
    );
    assert_eq!(
        V::ZERO
            .power_p::<Precision, Fixed<Const<10>>, false>(V::splat(-2.0), V::ZERO)
            .extract::<0>(),
        0.01,
        "10^-2"
    );
}

/// The fast tiers, each against its own contract: `Average`/`Medium` the one-word
/// rational (a few ulp), `Worst` the bit-pattern line (0.06 absolute in log2 units,
/// fastapprox's stated bound scaled to the base), `log2` still exact at powers of two
/// above `Worst` (the integer part is still the exponent).
#[test]
fn fast_tiers() {
    use thermite::math::policy::policies::{AveragePrecision, MediumPrecision, WorstPrecision};
    type Avg = AveragePrecision<Precision>;
    type Med = MediumPrecision<Precision>;
    type Wst = WorstPrecision<Precision>;

    let mut i = 0;
    while i < 2000 {
        let t = (i as f64 - 1000.0) / 17.0;
        let y = t.exp() * 1.000000123;
        let v = V::splat(y);
        let w = W::splat(y as f32);
        let want2 = libm::log2(y);
        let want10 = libm::log10(y);

        let a2 = V::ZERO.logarithm_p::<Avg, Fixed<Base2>, false>(v).extract::<0>();
        let a10 = V::ZERO.logarithm_p::<Avg, Fixed<Base10>, false>(v).extract::<0>();
        assert!(ulps64(a2, want2) <= 4.0, "Average log2({y:e}) = {a2:e}, want {want2:e}");
        assert!(
            ulps64(a10, want10) <= 4.0,
            "Average log10({y:e}) = {a10:e}, want {want10:e}"
        );

        let m2 = V::ZERO.logarithm_p::<Med, Fixed<Base2>, false>(v).extract::<0>();
        assert!(
            ulps64(m2, want2) <= 4.0,
            "f64 Medium log2({y:e}) = {m2:e}, want {want2:e}"
        );

        let w2 = V::ZERO.logarithm_p::<Wst, Fixed<Base2>, false>(v).extract::<0>();
        let w10 = V::ZERO.logarithm_p::<Wst, Fixed<Base10>, false>(v).extract::<0>();
        assert!((w2 - want2).abs() <= 0.06, "Worst log2({y:e}) = {w2:e}, want {want2:e}");
        assert!(
            (w10 - want10).abs() <= 0.06 * core::f64::consts::LOG10_2,
            "Worst log10({y:e}) = {w10:e}, want {want10:e}"
        );

        if (y as f32).is_finite() && y as f32 > 0.0 {
            let want2 = libm::log2f(y as f32);
            let a2 = W::ZERO.logarithm_p::<Avg, Fixed<Base2>, false>(w).extract::<0>();
            assert!(
                ulps32(a2, want2) <= 4.0,
                "f32 Average log2({y:e}) = {a2:e}, want {want2:e}"
            );
            // `Medium` f32: the shipped `ln`'s 9.45e-5 relative contract, in log2 units.
            let m2 = W::ZERO.logarithm_p::<Med, Fixed<Base2>, false>(w).extract::<0>();
            assert!(
                (m2 - want2).abs() <= 1e-4 * want2.abs().max(1.0),
                "f32 Medium log2({y:e}) = {m2:e}, want {want2:e}"
            );
            let w2 = W::ZERO.logarithm_p::<Wst, Fixed<Base2>, false>(w).extract::<0>();
            assert!(
                (w2 - want2).abs() <= 0.06,
                "f32 Worst log2({y:e}) = {w2:e}, want {want2:e}"
            );
        }
        i += 1;
    }

    for k in -1000..=1000 {
        let y = (k as f64).exp2();
        let a = V::ZERO
            .logarithm_p::<Avg, Fixed<Base2>, false>(V::splat(y))
            .extract::<0>();
        let m = V::ZERO
            .logarithm_p::<Med, Fixed<Base2>, false>(V::splat(y))
            .extract::<0>();
        assert_eq!(a, k as f64, "Average log2(2^{k})");
        assert_eq!(m, k as f64, "Medium log2(2^{k})");
    }
}

#[test]
fn special_values() {
    for name_got in [
        ("log2(0)", log2_64(0.0)),
        ("log2(inf)", log2_64(f64::INFINITY)),
        (
            "ln(0)",
            V::ZERO
                .logarithm_p::<Precision, Fixed<BaseE>, false>(V::ZERO)
                .extract::<0>(),
        ),
        (
            "log10(0)/Performance",
            V::ZERO
                .logarithm_p::<Performance, Fixed<Base10>, false>(V::ZERO)
                .extract::<0>(),
        ),
        (
            "log_3(0)",
            V::splat(3.0)
                .logarithm_p::<Precision, Dynamic, false>(V::ZERO)
                .extract::<0>(),
        ),
    ] {
        let want = if name_got.0.contains("inf") {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        };
        assert_eq!(name_got.1, want, "{}", name_got.0);
    }
    assert!(log2_64(-1.0).is_nan(), "log2(-1)");
    assert!(log2_64(f64::NAN).is_nan(), "log2(NaN)");
    assert!(
        V::ZERO
            .logarithm_p::<Precision, Fixed<BaseE>, true>(V::splat(-1.5))
            .extract::<0>()
            .is_nan(),
        "ln(1 - 1.5)"
    );
    assert_eq!(
        V::ZERO
            .logarithm_p::<Precision, Fixed<BaseE>, true>(V::splat(-1.0))
            .extract::<0>(),
        f64::NEG_INFINITY,
        "ln(1 - 1)"
    );
    assert_eq!(log2_64(1.0), 0.0, "log2(1)");
    assert_eq!(
        V::ZERO
            .logarithm_p::<Precision, Fixed<Base10>, false>(V::splat(1.0))
            .extract::<0>(),
        0.0,
        "log10(1)"
    );
}
