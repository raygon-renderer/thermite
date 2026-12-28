//! Differential coverage for the scalar integer dividers (`divider/mod.rs`),
//! the libdivide-derived fast-division machinery (`Divider`/`BranchfreeDivider`),
//! and their vector forms on every backend.
//!
//! Oracle is Rust's own `/`. For every integer type we sweep a mix of edge and
//! random `(divisor, x)` pairs through both the branching `Divider` and the
//! `BranchfreeDivider`, hitting the power-of-two (`multiplier == 0`) path, the
//! general `mullhi` + `ADD_MARKER` path, and (for signed) the `NEG_DIVISOR` path.
#![cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    target_arch = "wasm32",
    target_arch = "aarch64"
))]

mod harness;

use rand::RngExt;

use thermite::divider::{Denominator, UnsupportedDivisor};
use thermite::prelude::*;
use thermite::simd::Simd;
use thermite::vector::ops::DivMasked;
use thermite::{BranchfreeDivider, Divider, Vector};

macro_rules! div_check {
    ($t:ty, $signed:literal) => {{
        let mut rng = harness::rng();

        // Divisors: small values (powers of two AND non-powers), extremes, randoms.
        let small: &[$t] = &[1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 100, 127];
        let mut ds: Vec<$t> = small.iter().copied().collect();
        ds.push(<$t>::MAX);
        ds.push(<$t>::MAX / 2);
        ds.push(<$t>::MAX / 3);
        if $signed {
            for &v in small {
                ds.push((v as i64).wrapping_neg() as $t);
            }
            ds.push(<$t>::MIN);
            ds.push(<$t>::MIN + 1);
            ds.push(<$t>::MIN / 2);
        }
        for _ in 0..16 {
            let d: $t = rng.random();
            if d != 0 {
                ds.push(d);
            }
        }

        // Dividends: edges + randoms.
        let mut xs: Vec<$t> = vec![0, 1, 2, 3, 100, <$t>::MAX, <$t>::MAX - 1, <$t>::MAX / 2];
        if $signed {
            xs.push(<$t>::MIN);
            xs.push(<$t>::MIN + 1);
            xs.push(<$t>::MIN / 2);
        }
        for _ in 0..48 {
            xs.push(rng.random());
        }

        for &d in &ds {
            if d == 0 {
                continue;
            }
            let div = d.to_divider();
            // Unsigned branchfree does not support a divisor of 1.
            let bf = if !$signed && d == 1 {
                assert!(
                    d.try_to_branchfree_divider().is_err(),
                    "unsigned branchfree must reject 1"
                );
                None
            } else {
                let b = d.to_branchfree_divider();
                assert!(d.try_to_branchfree_divider().is_ok());
                Some(b)
            };

            for &x in &xs {
                // i_::MIN / -1 overflows Rust's `/` (and is UB-ish for the HW); skip it.
                if $signed && x == <$t>::MIN && d == (-1i64 as $t) {
                    continue;
                }
                assert_eq!(div.divide(x), x / d, "Divider: {} / {}", x, d);
                if let Some(bf) = bf {
                    assert_eq!(bf.divide(x), x / d, "BranchfreeDivider: {} / {}", x, d);
                }
            }
        }
    }};
}

#[test]
fn u8_div() {
    div_check!(u8, false);
}
#[test]
fn u16_div() {
    div_check!(u16, false);
}
#[test]
fn u32_div() {
    div_check!(u32, false);
}
#[test]
fn u64_div() {
    div_check!(u64, false);
}
#[test]
fn i8_div() {
    div_check!(i8, true);
}
#[test]
fn i16_div() {
    div_check!(i16, true);
}
#[test]
fn i32_div() {
    div_check!(i32, true);
}
#[test]
fn i64_div() {
    div_check!(i64, true);
}

/// Vectorized division: `vec / Divider`, `vec / BranchfreeDivider`, per-lane
/// `vec / VectorDivider` (via `to_divider`), and masked `div_c/_m/_z`. These run
/// in **debug** (unlike `divide.rs`, which skips debug), so they cover
/// `divider/vector.rs` and the `Vector` `Div`/`DivMasked` impls under cov-collect.
macro_rules! vdiv_check {
    ($reg:ty, $e:ty, $signed:literal) => {{
        type V = Vector<$reg>;
        let n = <V as GenericVector>::LANES;
        let mut rng = harness::rng();
        let rdv = |v: V| v.into_array().as_slice().to_vec();

        // written via wrapping_neg so the literals also type-check for the
        // unsigned instantiations (the `if $signed` arm is dead there).
        let mut consts: Vec<$e> = vec![2, 3, 4, 7, 8, 16, 100, <$e>::MAX, <$e>::MAX / 3];
        if $signed {
            consts.extend_from_slice(&[
                (2 as $e).wrapping_neg(),
                (3 as $e).wrapping_neg(),
                (7 as $e).wrapping_neg(),
                (8 as $e).wrapping_neg(),
                <$e>::MIN / 2,
            ]);
        }

        for &d in &consts {
            let dv = d.to_divider();
            let bf = (if $signed || d != 1 {
                Some(d.to_branchfree_divider())
            } else {
                None
            });
            for _ in 0..24 {
                let a: Vec<$e> = (0..n).map(|_| rng.random()).collect();
                let vnum = V::from_slice(&a);
                let got = rdv(vnum / dv);
                for i in 0..n {
                    assert_eq!(got[i], a[i].wrapping_div(d), "vec/Divider {} / {}", a[i], d);
                }
                if let Some(bf) = bf {
                    let gotb = rdv(vnum / bf);
                    for i in 0..n {
                        assert_eq!(gotb[i], a[i].wrapping_div(d), "vec/BF {} / {}", a[i], d);
                    }
                }
            }
        }

        // A branchfree divider of 0 divides everything to 0 (the SIMD `x / 0 == 0`).
        let bf0 = (0 as $e).to_branchfree_divider();
        for _ in 0..8 {
            let mut a: Vec<$e> = (0..n).map(|_| rng.random()).collect();
            a[0] = <$e>::MIN;
            a[n - 1] = <$e>::MAX;
            assert_eq!(rdv(V::from_slice(&a) / bf0), vec![0 as $e; n], "vec/BF {:?} / 0", a);
        }

        // Every power of two the type holds, one per lane, with the negations when signed
        // (so -1 and MIN too). The unsigned branchfree form has no divisor of 1.
        let mut pow2: Vec<$e> = (0..<$e>::BITS).map(|s| (1 as $e) << s).collect();
        if $signed {
            pow2.extend((0..<$e>::BITS - 1).map(|s| ((1 as $e) << s).wrapping_neg()));
        } else {
            pow2.remove(0);
        }
        let edges: [$e; 6] = [<$e>::MIN, <$e>::MIN + 1, (1 as $e).wrapping_neg(), 0, 1, <$e>::MAX];
        for start in 0..pow2.len() {
            let den: Vec<$e> = (0..n).map(|j| pow2[(start + j) % pow2.len()]).collect();
            let vdiv = V::from_slice(&den).to_divider();
            for &x in &edges {
                let want: Vec<$e> = den.iter().map(|&d| x.wrapping_div(d)).collect();
                assert_eq!(rdv(V::splat(x) / vdiv), want, "vec/VectorDivider {} / {:?}", x, den);
            }
        }

        for iter in 0..64 {
            let a: Vec<$e> = (0..n).map(|_| rng.random()).collect();
            let den: Vec<$e> = (0..n)
                .map(|j| {
                    // Some zero lanes: the per-lane divider gives 0 there.
                    if (iter + j) % 5 == 0 {
                        return 0;
                    }
                    // Powers of two take their own rounding fixup: 1, 2, 4 and -8, with 1 only
                    // where the branchfree form supports it.
                    if (iter + j) % 5 < 3 {
                        let pow2: [$e; 4] = if $signed { [1, 2, 4, (8 as $e).wrapping_neg()] } else { [2, 4, 8, 16] };
                        return pow2[(iter / 5 + j) % 4];
                    }
                    let mut d: $e = rng.random();
                    while d == 0 || (!$signed && d == 1) {
                        d = rng.random();
                    }
                    d
                })
                .collect();
            let vnum = V::from_slice(&a);
            let vden = V::from_slice(&den);
            let vdiv = vden.to_divider(); // VectorDivider (IntegerVector::to_divider)
            let plain: Vec<$e> = (0..n).map(|i| if den[i] == 0 { 0 } else { a[i].wrapping_div(den[i]) }).collect();
            assert_eq!(rdv(vnum / vdiv), plain, "vec/VectorDivider");

            let src = V::from_slice(&(0..n).map(|_| rng.random::<$e>()).collect::<Vec<_>>());
            let mask = vnum.cmp_lt(vden);
            let mb: Vec<bool> = (0..n).map(|i| a[i] < den[i]).collect();
            let sel = |t: &[$e], f: &[$e]| -> Vec<$e> { (0..n).map(|i| if mb[i] { t[i] } else { f[i] }).collect() };
            assert_eq!(rdv(vnum.div_c(mask, vdiv)), sel(&plain, &a), "div_c");
            assert_eq!(rdv(vnum.div_m(src, mask, vdiv)), sel(&plain, &rdv(src)), "div_m");
            assert_eq!(rdv(vnum.div_z(mask, vdiv)), sel(&plain, &vec![0 as $e; n]), "div_z");
        }
    }};
}

/// Every 8-bit divisor against every 8-bit numerator through the per-lane `VectorDivider`,
/// with a different divisor in each lane. 0 divides to 0, and the unsigned form skips 1.
macro_rules! vdiv_exhaustive_8 {
    ($reg:ty, $e:ty, $signed:literal) => {{
        type V = Vector<$reg>;
        let n = <V as GenericVector>::LANES;

        for base in (0..256usize).step_by(n) {
            let den: Vec<$e> = (0..n)
                .map(|j| {
                    let d = (base + j) as u8 as $e;
                    if !$signed && d == 1 { 0 } else { d }
                })
                .collect();
            let vdiv = V::from_slice(&den).to_divider();
            for x in 0..=255u8 {
                let x = x as $e;
                let got = (V::splat(x) / vdiv).into_array();
                for (&q, &d) in got.as_slice().iter().zip(&den) {
                    let want = if d == 0 { 0 } else { x.wrapping_div(d) };
                    assert_eq!(q, want, "vec/VectorDivider {} / {}", x, d);
                }
            }
        }
    }};
}

for_each_backend_concrete! {
    fn vector_div_8_exhaustive() {
        vdiv_exhaustive_8!(<S as Simd>::i8x16, i8, true);
        vdiv_exhaustive_8!(<S as Simd>::i8x32, i8, true);
        vdiv_exhaustive_8!(<S as Simd>::u8x16, u8, false);
        vdiv_exhaustive_8!(<S as Simd>::u8x32, u8, false);
    }
    fn vector_div_8() {
        vdiv_check!(<S as Simd>::i8x16, i8, true);
        vdiv_check!(<S as Simd>::u8x16, u8, false);
    }
    fn vector_div_16() {
        vdiv_check!(<S as Simd>::i16x8, i16, true);
        vdiv_check!(<S as Simd>::u16x8, u16, false);
        vdiv_check!(<S as Simd>::i16x16, i16, true);
        vdiv_check!(<S as Simd>::u16x16, u16, false);
    }
    fn vector_div_32() {
        vdiv_check!(<S as Simd>::u32x4, u32, false);
        vdiv_check!(<S as Simd>::i32x4, i32, true);
        vdiv_check!(<S as Simd>::u32x8, u32, false);
        vdiv_check!(<S as Simd>::i32x8, i32, true);
        vdiv_check!(<S as Simd>::u32x16, u32, false);
        vdiv_check!(<S as Simd>::i32x16, i32, true);
    }
    fn vector_div_64() {
        vdiv_check!(<S as Simd>::u64x2, u64, false);
        vdiv_check!(<S as Simd>::i64x2, i64, true);
        vdiv_check!(<S as Simd>::u64x4, u64, false);
        vdiv_check!(<S as Simd>::i64x4, i64, true);
        vdiv_check!(<S as Simd>::u64x8, u64, false);
        vdiv_check!(<S as Simd>::i64x8, i64, true);
    }
}

#[test]
fn d_zero_constructs() {
    let _ = 0u32.to_divider();
    let _ = 0i32.to_divider();
}

/// A divisor of 0: the branchfree dividers divide every value to 0 (free: only the
/// constants differ), the branching one is unspecified, and every `try_` rejects it.
#[test]
fn zero_divisor() {
    macro_rules! check {
        ($t:ty, $bf:ident, $try_bf:ident, $try_d:ident) => {{
            let bf = BranchfreeDivider::$bf(0);
            let mut xs: Vec<$t> = vec![
                0,
                1,
                2,
                3,
                100,
                <$t>::MAX,
                <$t>::MAX - 1,
                <$t>::MIN,
                <$t>::MIN.wrapping_add(1),
            ];
            xs.push((1 as $t).wrapping_neg());
            let mut rng = harness::rng();
            for _ in 0..200 {
                xs.push(rng.random());
            }
            for x in xs {
                assert_eq!(bf.divide(x), 0, "{} BranchfreeDivider(0).divide({})", stringify!($t), x);
            }
            assert!(
                BranchfreeDivider::$try_bf(0).is_none(),
                "{} BranchfreeDivider::try(0)",
                stringify!($t)
            );
            assert!(Divider::$try_d(0).is_none(), "{} Divider::try(0)", stringify!($t));
            assert!(Divider::$try_d(7).is_some(), "{} Divider::try(7)", stringify!($t));
            assert!((0 as $t).try_to_divider().is_err());
            assert!((0 as $t).try_to_branchfree_divider().is_err());
        }};
    }
    check!(u8, u8, try_u8, try_u8);
    check!(u16, u16, try_u16, try_u16);
    check!(u32, u32, try_u32, try_u32);
    check!(u64, u64, try_u64, try_u64);
    check!(i8, i8, try_i8, try_i8);
    check!(i16, i16, try_i16, try_i16);
    check!(i32, i32, try_i32, try_i32);
    check!(i64, i64, try_i64, try_i64);
}

#[test]
#[should_panic]
fn unsigned_branchfree_one_panics() {
    let _ = BranchfreeDivider::u32(1);
}

#[test]
fn signed_branchfree_one_ok() {
    let bf = BranchfreeDivider::i32(1);
    for x in [-7, -1, 0, 1, 123, i32::MAX, i32::MIN] {
        assert_eq!(bf.divide(x), x);
    }
}

#[test]
fn signed_min_by_minus_one_wraps() {
    assert_eq!(Divider::i32(-1).divide(i32::MIN), i32::MIN);
    assert_eq!(BranchfreeDivider::i32(-1).divide(i32::MIN), i32::MIN);
    assert_eq!(Divider::i64(-1).divide(i64::MIN), i64::MIN);
    assert_eq!(BranchfreeDivider::i64(-1).divide(i64::MIN), i64::MIN);
}

#[test]
fn from_and_tryfrom() {
    let du: Divider<u32> = Divider::from(7u32);
    assert_eq!(du.divide(100), 100 / 7);
    let di: Divider<i32> = Divider::from(-7i32);
    assert_eq!(di.divide(100), 100 / -7);
    assert!(BranchfreeDivider::<u32>::try_from(1u32).is_err());
    assert_eq!(BranchfreeDivider::<u32>::try_from(7u32).unwrap().divide(100), 100 / 7);
    let bi: BranchfreeDivider<i32> = BranchfreeDivider::from(-3i32);
    assert_eq!(bi.divide(100), 100 / -3);
}

#[test]
fn accessors_eq_clone_deref() {
    let a = Divider::u32(7);
    let b = 7u32.to_divider();
    assert_eq!(a, b); // PartialEq
    let c = a; // Copy
    assert_eq!(c.multiplier(), a.multiplier());
    assert_eq!(c.shift(), a.shift());
    let bf = BranchfreeDivider::u32(7);
    let _ = bf.multiplier();
    let _ = bf.shift();
    let bf2 = bf; // Copy
    assert!(bf == bf2); // PartialEq on BranchfreeDivider

    #[allow(clippy::clone_on_copy)]
    let a_cl = a.clone();
    assert_eq!(a_cl, a);
    #[allow(clippy::clone_on_copy)]
    let bf_cl = bf.clone();
    assert!(bf_cl == bf);
    let ds = format!("{a:?}");
    assert!(
        ds.contains("Divider") && ds.contains("multiplier") && ds.contains("shift"),
        "{ds}"
    );
    let bs = format!("{bf:?}");
    assert!(bs.contains("BranchfreeDivider"), "{bs}");
}

#[test]
fn unsupported_divisor_error() {
    let e = BranchfreeDivider::<u32>::try_from(1u32).unwrap_err();
    assert_eq!(format!("{e}"), "unsupported divisor");
    let _ = format!("{e:?}");
    let _: &dyn core::error::Error = &e as &dyn core::error::Error;
    let _ = UnsupportedDivisor;
}
