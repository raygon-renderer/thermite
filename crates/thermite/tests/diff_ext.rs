//! Extended-op differential coverage for `ArrayRegister` (wide vectors) and
//! `ReducedRegister` (narrow vectors): the masked `_c`/`_m`/`_z` variants,
//! broadcast, reverse, classification predicates, signed ops, gather/scatter,
//! masked load/store, and the `NumericRegister` reductions the basic `diff_ops`
//! suite doesn't reach. Every backend register is run against the `Scalar`
//! reference at the same element type x width, so the emulated `ArrayRegister`
//! and `ReducedRegister` delegation paths (blendv / zz / nz, lane routing, the
//! split/recombine helpers) are all exercised.
#![cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    target_arch = "wasm32",
    target_arch = "aarch64"
))]

mod harness;

use generic_array::typenum::Unsigned;
use harness::Tol;

use thermite::register::{
    BitwiseRegister as _, CoreRegister, FloatRegister as _, NumericRegister as _, Register,
};
use thermite::simd::{Simd, Simd3A};

use thermite::backend::scalar::Scalar;

// Label suffixing: labels are runtime strings (`harness::label::<S>(..)`), so
// `concat!` is out. The tail may be any `concat!`-able list.
macro_rules! lbl {
    ($l:expr, $($s:expr),+ $(,)?) => {
        &format!("{}{}", $l, concat!($($s),+))
    };
}

macro_rules! n_of {
    ($ut:ty) => {
        <<$ut as CoreRegister>::Lanes as Unsigned>::USIZE
    };
}

/// Masked binary op: `_c` (merge-with-self), `_m` (merge-with-src), `_z` (zero).
macro_rules! mbin {
    ($label:expr, $ut:ty, $rf:ty, $method:ident, $tol:expr) => {
        paste::paste! {{
            let mut rng = harness::rng();
            type E = <$ut as Register>::Element;
            let n = n_of!($ut);
            let (xs, ys) = harness::corpus_pair::<E>(n, &mut rng);
            let pats = harness::mask_patterns(n, 64, &mut rng);
            for (k, (x, y)) in xs.iter().zip(ys.iter()).take(600).enumerate() {
                let mp = &pats[k % pats.len()];
                let (mu, mr) = (harness::build_mask::<$ut>(mp), harness::build_mask::<$rf>(mp));
                let (au, bu) = (harness::make_array::<$ut>(x), harness::make_array::<$ut>(y));
                let (ar, br) = (harness::make_array::<$rf>(x), harness::make_array::<$rf>(y));
                let (su, sr) = (harness::make_array::<$ut>(x), harness::make_array::<$rf>(x));
                harness::assert_lanes_eq(lbl!($label," [", stringify!($method), "_c]"), &[x.as_slice(), y.as_slice()],
                    &harness::read::<$ut>(&<$ut>::[<$method _c>](mu, au, bu)),
                    &harness::read::<$rf>(&<$rf>::[<$method _c>](mr, ar, br)), $tol);
                harness::assert_lanes_eq(lbl!($label," [", stringify!($method), "_m]"), &[x.as_slice(), y.as_slice()],
                    &harness::read::<$ut>(&<$ut>::[<$method _m>](su, mu, au, bu)),
                    &harness::read::<$rf>(&<$rf>::[<$method _m>](sr, mr, ar, br)), $tol);
                harness::assert_lanes_eq(lbl!($label," [", stringify!($method), "_z]"), &[x.as_slice(), y.as_slice()],
                    &harness::read::<$ut>(&<$ut>::[<$method _z>](mu, au, bu)),
                    &harness::read::<$rf>(&<$rf>::[<$method _z>](mr, ar, br)), $tol);
            }
        }}
    };
}

/// Masked unary op: `_c` / `_m` / `_z`.
macro_rules! munary {
    ($label:expr, $ut:ty, $rf:ty, $method:ident, $tol:expr) => {
        paste::paste! {{
            let mut rng = harness::rng();
            type E = <$ut as Register>::Element;
            let n = n_of!($ut);
            let (xs, ys) = harness::corpus_pair::<E>(n, &mut rng);
            let pats = harness::mask_patterns(n, 64, &mut rng);
            for (k, x) in xs.iter().take(600).enumerate() {
                let mp = &pats[k % pats.len()];
                let (mu, mr) = (harness::build_mask::<$ut>(mp), harness::build_mask::<$rf>(mp));
                let (vu, vr) = (harness::make_array::<$ut>(x), harness::make_array::<$rf>(x));
                let (su, sr) = (harness::make_array::<$ut>(&ys[k % ys.len()]), harness::make_array::<$rf>(&ys[k % ys.len()]));
                harness::assert_lanes_eq(lbl!($label," [", stringify!($method), "_c]"), &[x.as_slice()],
                    &harness::read::<$ut>(&<$ut>::[<$method _c>](mu, vu)),
                    &harness::read::<$rf>(&<$rf>::[<$method _c>](mr, vr)), $tol);
                harness::assert_lanes_eq(lbl!($label," [", stringify!($method), "_m]"), &[x.as_slice()],
                    &harness::read::<$ut>(&<$ut>::[<$method _m>](su, mu, vu)),
                    &harness::read::<$rf>(&<$rf>::[<$method _m>](sr, mr, vr)), $tol);
                harness::assert_lanes_eq(lbl!($label," [", stringify!($method), "_z]"), &[x.as_slice()],
                    &harness::read::<$ut>(&<$ut>::[<$method _z>](mu, vu)),
                    &harness::read::<$rf>(&<$rf>::[<$method _z>](mr, vr)), $tol);
            }
        }}
    };
}

/// `broadcast::<0>` + masked variants, and `broadcastv(idx)` + masked variants.
macro_rules! bcast {
    ($label:expr, $ut:ty, $rf:ty, $tol:expr) => {
        paste::paste! {{
            let mut rng = harness::rng();
            type E = <$ut as Register>::Element;
            let n = n_of!($ut);
            let pats = harness::mask_patterns(n, 64, &mut rng);
            for (k, x) in harness::corpus::<E>(n, &mut rng).iter().take(400).enumerate() {
                let mp = &pats[k % pats.len()];
                let (mu, mr) = (harness::build_mask::<$ut>(mp), harness::build_mask::<$rf>(mp));
                let (vu, vr) = (harness::make_array::<$ut>(x), harness::make_array::<$rf>(x));
                let (su, sr) = (harness::make_array::<$ut>(x), harness::make_array::<$rf>(x));
                // broadcast::<0>
                harness::assert_lanes_eq(lbl!($label," [broadcast0]"), &[x.as_slice()],
                    &harness::read::<$ut>(&<$ut>::broadcast::<0>(vu)),
                    &harness::read::<$rf>(&<$rf>::broadcast::<0>(vr)), $tol);
                harness::assert_lanes_eq(lbl!($label," [broadcast0_c]"), &[x.as_slice()],
                    &harness::read::<$ut>(&<$ut>::broadcast_c::<0>(mu, vu)),
                    &harness::read::<$rf>(&<$rf>::broadcast_c::<0>(mr, vr)), $tol);
                harness::assert_lanes_eq(lbl!($label," [broadcast0_m]"), &[x.as_slice()],
                    &harness::read::<$ut>(&<$ut>::broadcast_m::<0>(su, mu, vu)),
                    &harness::read::<$rf>(&<$rf>::broadcast_m::<0>(sr, mr, vr)), $tol);
                harness::assert_lanes_eq(lbl!($label," [broadcast0_z]"), &[x.as_slice()],
                    &harness::read::<$ut>(&<$ut>::broadcast_z::<0>(mu, vu)),
                    &harness::read::<$rf>(&<$rf>::broadcast_z::<0>(mr, vr)), $tol);
                // broadcastv(idx) for the last lane + masked variants
                let idx = n - 1;
                harness::assert_lanes_eq(lbl!($label," [broadcastv]"), &[x.as_slice()],
                    &harness::read::<$ut>(&<$ut>::broadcastv(vu, idx)),
                    &harness::read::<$rf>(&<$rf>::broadcastv(vr, idx)), $tol);
                harness::assert_lanes_eq(lbl!($label," [broadcastv_c]"), &[x.as_slice()],
                    &harness::read::<$ut>(&<$ut>::broadcastv_c(mu, vu, idx)),
                    &harness::read::<$rf>(&<$rf>::broadcastv_c(mr, vr, idx)), $tol);
                harness::assert_lanes_eq(lbl!($label," [broadcastv_m]"), &[x.as_slice()],
                    &harness::read::<$ut>(&<$ut>::broadcastv_m(su, mu, vu, idx)),
                    &harness::read::<$rf>(&<$rf>::broadcastv_m(sr, mr, vr, idx)), $tol);
                harness::assert_lanes_eq(lbl!($label," [broadcastv_z]"), &[x.as_slice()],
                    &harness::read::<$ut>(&<$ut>::broadcastv_z(mu, vu, idx)),
                    &harness::read::<$rf>(&<$rf>::broadcastv_z(mr, vr, idx)), $tol);
            }
        }}
    };
}

/// `reverse` + masked variants.
macro_rules! rev {
    ($label:expr, $ut:ty, $rf:ty, $tol:expr) => {{
        let mut rng = harness::rng();
        type E = <$ut as Register>::Element;
        let n = n_of!($ut);
        let pats = harness::mask_patterns(n, 64, &mut rng);
        for (k, x) in harness::corpus::<E>(n, &mut rng).iter().take(400).enumerate() {
            let mp = &pats[k % pats.len()];
            let (mu, mr) = (harness::build_mask::<$ut>(mp), harness::build_mask::<$rf>(mp));
            let (vu, vr) = (harness::make_array::<$ut>(x), harness::make_array::<$rf>(x));
            let (su, sr) = (harness::make_array::<$ut>(x), harness::make_array::<$rf>(x));
            harness::assert_lanes_eq(
                lbl!($label, " [reverse]"),
                &[x.as_slice()],
                &harness::read::<$ut>(&<$ut>::reverse(vu)),
                &harness::read::<$rf>(&<$rf>::reverse(vr)),
                $tol,
            );
            harness::assert_lanes_eq(
                lbl!($label, " [reverse_c]"),
                &[x.as_slice()],
                &harness::read::<$ut>(&<$ut>::reverse_c(mu, vu)),
                &harness::read::<$rf>(&<$rf>::reverse_c(mr, vr)),
                $tol,
            );
            harness::assert_lanes_eq(
                lbl!($label, " [reverse_m]"),
                &[x.as_slice()],
                &harness::read::<$ut>(&<$ut>::reverse_m(su, mu, vu)),
                &harness::read::<$rf>(&<$rf>::reverse_m(sr, mr, vr)),
                $tol,
            );
            harness::assert_lanes_eq(
                lbl!($label, " [reverse_z]"),
                &[x.as_slice()],
                &harness::read::<$ut>(&<$ut>::reverse_z(mu, vu)),
                &harness::read::<$rf>(&<$rf>::reverse_z(mr, vr)),
                $tol,
            );
        }
    }};
}

/// Classification predicate (mask result), checked lane-by-lane vs Scalar.
macro_rules! pred {
    ($label:expr, $ut:ty, $rf:ty, $method:ident) => {{
        let mut rng = harness::rng();
        type E = <$ut as Register>::Element;
        let n = n_of!($ut);
        for x in harness::corpus::<E>(n, &mut rng).iter().take(500) {
            let gm = harness::read_mask::<$ut>(<$ut>::$method(harness::make_array::<$ut>(x)), n);
            let wm = harness::read_mask::<$rf>(<$rf>::$method(harness::make_array::<$rf>(x)), n);
            assert_eq!(gm, wm, "{} [{}]", $label, stringify!($method));
        }
    }};
}

/// SignedRegister ops: `signum` (exact), `is_negative`/`is_positive` (mask),
/// and the `select_negative` ternary.
macro_rules! signed_ext {
    ($label:expr, $ut:ty, $rf:ty) => {{
        diff_unary!($label, $ut, $rf, signum, Tol::Exact);
        let mut rng = harness::rng();
        type E = <$ut as Register>::Element;
        let n = n_of!($ut);
        let xs = harness::corpus::<E>(n, &mut rng);
        let ys = harness::corpus::<E>(n, &mut rng);
        // Trait-qualified: on the bare 1-lane oracle (`i32`) the unqualified call is the
        // inherent `i32::is_positive` (`> 0`), not the register's (`>= 0`).
        use thermite::register::SignedRegister as SR;
        for (k, x) in xs.iter().take(400).enumerate() {
            assert_eq!(
                harness::read_mask::<$ut>(<$ut as SR>::is_negative(harness::make_array::<$ut>(x)), n),
                harness::read_mask::<$rf>(<$rf as SR>::is_negative(harness::make_array::<$rf>(x)), n),
                "{} [is_negative]",
                $label,
            );
            assert_eq!(
                harness::read_mask::<$ut>(<$ut as SR>::is_positive(harness::make_array::<$ut>(x)), n),
                harness::read_mask::<$rf>(<$rf as SR>::is_positive(harness::make_array::<$rf>(x)), n),
                "{} [is_positive]",
                $label,
            );
            // select_negative(value, on_neg, on_pos): self<0 ? on_neg : on_pos
            let y = &ys[k % ys.len()];
            harness::assert_lanes_eq(
                lbl!($label, " [select_negative]"),
                &[x.as_slice(), y.as_slice()],
                &harness::read::<$ut>(&<$ut>::select_negative(
                    harness::make_array::<$ut>(x),
                    harness::make_array::<$ut>(y),
                    harness::make_array::<$ut>(x),
                )),
                &harness::read::<$rf>(&<$rf>::select_negative(
                    harness::make_array::<$rf>(x),
                    harness::make_array::<$rf>(y),
                    harness::make_array::<$rf>(x),
                )),
                Tol::Exact,
            );
        }
    }};
}

/// `offset` / `indexed` (deterministic, no inputs).
macro_rules! offset_indexed {
    ($label:expr, $ut:ty, $rf:ty) => {{
        harness::assert_lanes_eq(
            lbl!($label, " [offset]"),
            &[],
            &harness::read::<$ut>(&<$ut>::offset()),
            &harness::read::<$rf>(&<$rf>::offset()),
            Tol::Exact,
        );
        harness::assert_lanes_eq(
            lbl!($label, " [indexed]"),
            &[],
            &harness::read::<$ut>(&<$ut>::indexed()),
            &harness::read::<$rf>(&<$rf>::indexed()),
            Tol::Exact,
        );
    }};
}

/// `min_max_element`. When `$finite`, inputs containing NaN/Inf are skipped: a
/// horizontal min/max reduction over NaN/Inf is order-dependent and the
/// asymmetric (non-IEEE) propagation legitimately diverges between the array
/// (tree) reduction and the scalar (sequential) one. Over finite values it is
/// exact.
macro_rules! min_max {
    ($label:expr, $ut:ty, $rf:ty, $finite:literal) => {{
        use harness::Diff as _;
        let mut rng = harness::rng();
        type E = <$ut as Register>::Element;
        let n = n_of!($ut);
        // For floats, min/max of equal-but-opposite-sign zeros yields an
        // impl-defined sign; `Rel(0.0)` treats +0.0 == -0.0 (via the got==want
        // short-circuit) while still requiring numeric equality otherwise.
        // Integers are bit-exact.
        let tol = if $finite { Tol::Rel(0.0) } else { Tol::Exact };
        for x in harness::corpus::<E>(n, &mut rng).iter().take(400) {
            if $finite && x.iter().any(|v| !v.finite()) {
                continue;
            }
            let (gmin, gmax) = <$ut>::min_max_element(harness::make_array::<$ut>(x));
            let (wmin, wmax) = <$rf>::min_max_element(harness::make_array::<$rf>(x));
            harness::assert_lanes_eq(lbl!($label, " [min_max.min]"), &[x.as_slice()], &[gmin], &[wmin], tol);
            harness::assert_lanes_eq(lbl!($label, " [min_max.max]"), &[x.as_slice()], &[gmax], &[wmax], tol);
        }
    }};
}

/// `pairwise_sum` against the definition: `out[i] = c[2i] + c[2i+1]` over the
/// concatenation `c = [lo, hi]`, wrapping. `relaxed_pairwise_sum` must return
/// the same sums in any order, so it is compared as a sorted multiset.
macro_rules! pairwise_exact {
    ($label:expr, $ut:ty, $e:ty) => {{
        let mut rng = harness::rng();
        let n = n_of!($ut);
        let (xs, ys) = harness::corpus_pair::<$e>(n, &mut rng);
        for (x, y) in xs.iter().zip(ys.iter()).take(400) {
            let c: Vec<$e> = x.iter().chain(y.iter()).copied().collect();
            let mut want: Vec<$e> = (0..n).map(|i| c[2 * i].wrapping_add(c[2 * i + 1])).collect();
            let (a, b) = (harness::make_array::<$ut>(x), harness::make_array::<$ut>(y));

            let got = harness::read::<$ut>(&<$ut>::pairwise_sum(a, b));
            harness::assert_lanes_eq(
                lbl!($label, " [pairwise_sum]"),
                &[x.as_slice(), y.as_slice()],
                &got,
                &want,
                Tol::Exact,
            );

            let mut got = harness::read::<$ut>(&<$ut>::relaxed_pairwise_sum(a, b));
            got.sort_unstable();
            want.sort_unstable();
            harness::assert_lanes_eq(
                lbl!($label, " [relaxed_pairwise_sum, sorted]"),
                &[x.as_slice(), y.as_slice()],
                &got,
                &want,
                Tol::Exact,
            );
        }
    }};
}

/// Float `pairwise_sum` against the definition (one rounding per lane, so exact).
macro_rules! pairwise_exact_float {
    ($label:expr, $ut:ty, $e:ty) => {{
        let mut rng = harness::rng();
        let n = n_of!($ut);
        let (xs, ys) = harness::corpus_pair::<$e>(n, &mut rng);
        for (x, y) in xs.iter().zip(ys.iter()).take(400) {
            let c: Vec<$e> = x.iter().chain(y.iter()).copied().collect();
            let want: Vec<$e> = (0..n).map(|i| c[2 * i] + c[2 * i + 1]).collect();
            let (a, b) = (harness::make_array::<$ut>(x), harness::make_array::<$ut>(y));
            let got = harness::read::<$ut>(&<$ut>::pairwise_sum(a, b));
            harness::assert_lanes_eq(
                lbl!($label, " [pairwise_sum]"),
                &[x.as_slice(), y.as_slice()],
                &got,
                &want,
                Tol::Exact,
            );
        }
    }};
}

/// Lane-count-agnostic reductions: offset/indexed + min/max. Safe for any width,
/// including the odd 3-lane reduced registers. `$finite` skips NaN/Inf for floats.
macro_rules! numred_basic {
    ($label:expr, $ut:ty, $rf:ty, $finite:literal) => {{
        offset_indexed!($label, $ut, $rf);
        min_max!($label, $ut, $rf, $finite);
    }};
}

/// Integer reductions on EVEN-width registers: `sort` plus the basics. The
/// pairwise sums have their own exact test (`pairwise_exact!`).
macro_rules! numred_int {
    ($label:expr, $ut:ty, $rf:ty) => {{
        diff_unary!($label, $ut, $rf, sort, Tol::Exact);
        numred_basic!($label, $ut, $rf, false);
    }};
}

mod ext {
    use super::*;

    /// Float register extended ops. Masked *arithmetic* is intentionally NOT
    /// differenced here: the optimized pre-AVX512 `_c` form (`self + (rhs &
    /// mask)`) is not bit-identical to a blendv on signed zeros, so it legitimately
    /// diverges from the scalar reference. The select-based ops (broadcast /
    /// reverse and their masked variants) and the predicates have no such quirk,
    /// and the masked-merge code paths themselves are covered via integer ops.
    macro_rules! float_ext {
        ($ut:ty, $rf:ty, $l:expr) => {{
            bcast!($l, $ut, $rf, Tol::Exact);
            rev!($l, $ut, $rf, Tol::Exact);
            pred!($l, $ut, $rf, is_nan);
            pred!($l, $ut, $rf, is_finite);
            pred!($l, $ut, $rf, is_infinite);
            pred!($l, $ut, $rf, is_normal);
        }};
    }

    /// Integer register extended ops.
    macro_rules! int_ext {
        ($ut:ty, $rf:ty, $l:expr) => {{
            mbin!($l, $ut, $rf, add, Tol::Exact);
            mbin!($l, $ut, $rf, sub, Tol::Exact);
            mbin!($l, $ut, $rf, mul, Tol::Exact);
            mbin!($l, $ut, $rf, min, Tol::Exact);
            mbin!($l, $ut, $rf, max, Tol::Exact);
            mbin!($l, $ut, $rf, bitand, Tol::Exact);
            mbin!($l, $ut, $rf, bitor, Tol::Exact);
            mbin!($l, $ut, $rf, bitxor, Tol::Exact);
            munary!($l, $ut, $rf, not, Tol::Exact);
            bcast!($l, $ut, $rf, Tol::Exact);
            rev!($l, $ut, $rf, Tol::Exact);
        }};
    }

    /// Cross-element-width numeric casts on wide vectors. Because a wider element
    /// needs more inner registers for the same lane count, these route through the
    /// `impl_casts!` cross-`N` machinery in array.rs (e.g. f32x16 = Array<_,2> ->
    /// f64x16 = Array<_,4>). Oracled against the scalar backend (`as` semantics);
    /// same-kind widen/narrow is exact on both sides.
    macro_rules! casts {
        () => {{
            cast_diff!(
                harness::label::<S>("f32->f64"),
                <S as Simd>::f32x16,
                <S as Simd>::f64x16,
                <Scalar as Simd>::f32x16,
                <Scalar as Simd>::f64x16,
                f32,
                |x| x,
                Tol::Exact
            );
            cast_diff!(
                harness::label::<S>("f64->f32"),
                <S as Simd>::f64x16,
                <S as Simd>::f32x16,
                <Scalar as Simd>::f64x16,
                <Scalar as Simd>::f32x16,
                f64,
                |x| x,
                Tol::Exact
            );
            cast_diff!(
                harness::label::<S>("i32->i64"),
                <S as Simd>::i32x16,
                <S as Simd>::i64x16,
                <Scalar as Simd>::i32x16,
                <Scalar as Simd>::i64x16,
                i32,
                |x| x,
                Tol::Exact
            );
            cast_diff!(
                harness::label::<S>("i64->i32"),
                <S as Simd>::i64x16,
                <S as Simd>::i32x16,
                <Scalar as Simd>::i64x16,
                <Scalar as Simd>::i32x16,
                i64,
                |x| x,
                Tol::Exact
            );
            cast_diff!(
                harness::label::<S>("u32->u64"),
                <S as Simd>::u32x16,
                <S as Simd>::u64x16,
                <Scalar as Simd>::u32x16,
                <Scalar as Simd>::u64x16,
                u32,
                |x| x,
                Tol::Exact
            );
            cast_diff!(
                harness::label::<S>("u64->u32"),
                <S as Simd>::u64x16,
                <S as Simd>::u32x16,
                <Scalar as Simd>::u64x16,
                <Scalar as Simd>::u32x16,
                u64,
                |x| x,
                Tol::Exact
            );
        }};
    }

    // Zero-arg only so the body sits above the leaf macros it uses while the
    // stamping happens below them (macro_rules are textually scoped).
    macro_rules! suite {
        () => {
            for_each_backend_concrete! {
                fn floats() {
                    float_ext!(
                        <S as Simd>::f32x16,
                        <Scalar as Simd>::f32x16,
                        harness::label::<S>("f32x16")
                    );
                    float_ext!(
                        <S as Simd>::f64x8,
                        <Scalar as Simd>::f64x8,
                        harness::label::<S>("f64x8")
                    );
                    numred_basic!(
                        harness::label::<S>("f32x16"),
                        <S as Simd>::f32x16,
                        <Scalar as Simd>::f32x16,
                        true
                    );
                    numred_basic!(
                        harness::label::<S>("f64x8"),
                        <S as Simd>::f64x8,
                        <Scalar as Simd>::f64x8,
                        true
                    );
                }
                fn ints() {
                    int_ext!(
                        <S as Simd>::i32x16,
                        <Scalar as Simd>::i32x16,
                        harness::label::<S>("i32x16")
                    );
                    int_ext!(
                        <S as Simd>::u32x16,
                        <Scalar as Simd>::u32x16,
                        harness::label::<S>("u32x16")
                    );
                    int_ext!(
                        <S as Simd>::i64x8,
                        <Scalar as Simd>::i64x8,
                        harness::label::<S>("i64x8")
                    );
                    int_ext!(
                        <S as Simd>::u64x8,
                        <Scalar as Simd>::u64x8,
                        harness::label::<S>("u64x8")
                    );
                    numred_int!(
                        harness::label::<S>("i32x16"),
                        <S as Simd>::i32x16,
                        <Scalar as Simd>::i32x16
                    );
                    numred_int!(
                        harness::label::<S>("u64x8"),
                        <S as Simd>::u64x8,
                        <Scalar as Simd>::u64x8
                    );
                    signed_ext!(
                        harness::label::<S>("i32x16"),
                        <S as Simd>::i32x16,
                        <Scalar as Simd>::i32x16
                    );
                    signed_ext!(
                        harness::label::<S>("i64x8"),
                        <S as Simd>::i64x8,
                        <Scalar as Simd>::i64x8
                    );
                }
                fn casts() {
                    casts!();
                }
                fn pairwise() {
                    use thermite::simd::NativeSimd;
                    pairwise_exact!(harness::label::<S>("i8x16"), <S as Simd>::i8x16, i8);
                    pairwise_exact!(harness::label::<S>("u8x16"), <S as Simd>::u8x16, u8);
                    pairwise_exact!(harness::label::<S>("i8xN"), <S as NativeSimd>::i8xN, i8);
                    pairwise_exact!(harness::label::<S>("u8xN"), <S as NativeSimd>::u8xN, u8);
                    pairwise_exact!(harness::label::<S>("i16x8"), <S as Simd>::i16x8, i16);
                    pairwise_exact!(harness::label::<S>("u16x16"), <S as Simd>::u16x16, u16);
                    pairwise_exact!(harness::label::<S>("i16xN"), <S as NativeSimd>::i16xN, i16);
                    pairwise_exact!(harness::label::<S>("u16xN"), <S as NativeSimd>::u16xN, u16);
                    pairwise_exact!(harness::label::<S>("i32x4"), <S as Simd>::i32x4, i32);
                    pairwise_exact!(harness::label::<S>("i32x16"), <S as Simd>::i32x16, i32);
                    pairwise_exact!(harness::label::<S>("u32xN"), <S as NativeSimd>::u32xN, u32);
                    pairwise_exact!(harness::label::<S>("i64x2"), <S as Simd>::i64x2, i64);
                    pairwise_exact!(harness::label::<S>("u64x8"), <S as Simd>::u64x8, u64);
                    pairwise_exact!(harness::label::<S>("i64xN"), <S as NativeSimd>::i64xN, i64);
                    pairwise_exact_float!(harness::label::<S>("f32x4"), <S as Simd>::f32x4, f32);
                    pairwise_exact_float!(harness::label::<S>("f32x16"), <S as Simd>::f32x16, f32);
                    pairwise_exact_float!(harness::label::<S>("f64x8"), <S as Simd>::f64x8, f64);
                    pairwise_exact_float!(harness::label::<S>("f32xN"), <S as NativeSimd>::f32xN, f32);

                    // Reduced (padded) registers on the SIMD backends.
                    pairwise_exact!(harness::label::<S>("i8x2"), <S as Simd>::i8x2, i8);
                    pairwise_exact!(harness::label::<S>("u8x4"), <S as Simd>::u8x4, u8);
                    pairwise_exact!(harness::label::<S>("i8x8"), <S as Simd>::i8x8, i8);
                    pairwise_exact!(harness::label::<S>("i16x2"), <S as Simd>::i16x2, i16);
                    pairwise_exact!(harness::label::<S>("u16x4"), <S as Simd>::u16x4, u16);
                    pairwise_exact!(harness::label::<S>("i32x2"), <S as Simd>::i32x2, i32);
                    pairwise_exact!(harness::label::<S>("i32x3A"), <S as Simd3A>::i32x3A, i32);
                    pairwise_exact!(harness::label::<S>("u64x3A"), <S as Simd3A>::u64x3A, u64);
                    pairwise_exact_float!(harness::label::<S>("f32x2"), <S as Simd>::f32x2, f32);
                    pairwise_exact_float!(harness::label::<S>("f32x3A"), <S as Simd3A>::f32x3A, f32);
                    pairwise_exact_float!(harness::label::<S>("f64x3A"), <S as Simd3A>::f64x3A, f64);
                }
                fn reverse_x2() {
                    rev!(harness::label::<S>("i64x2"), <S as Simd>::i64x2, <Scalar as Simd>::i64x2, Tol::Exact);
                    rev!(harness::label::<S>("u64x2"), <S as Simd>::u64x2, <Scalar as Simd>::u64x2, Tol::Exact);
                    rev!(harness::label::<S>("f64x2"), <S as Simd>::f64x2, <Scalar as Simd>::f64x2, Tol::Exact);
                }
                fn one_lane() {
                    float_ext!(<S as Simd>::f32x1, <Scalar as Simd>::f32x1, harness::label::<S>("f32x1"));
                    float_ext!(<S as Simd>::f64x1, <Scalar as Simd>::f64x1, harness::label::<S>("f64x1"));
                    int_ext!(<S as Simd>::i32x1, <Scalar as Simd>::i32x1, harness::label::<S>("i32x1"));
                    int_ext!(<S as Simd>::u32x1, <Scalar as Simd>::u32x1, harness::label::<S>("u32x1"));
                    int_ext!(<S as Simd>::i64x1, <Scalar as Simd>::i64x1, harness::label::<S>("i64x1"));
                    int_ext!(<S as Simd>::u64x1, <Scalar as Simd>::u64x1, harness::label::<S>("u64x1"));
                    numred_basic!(harness::label::<S>("f32x1"), <S as Simd>::f32x1, <Scalar as Simd>::f32x1, true);
                    numred_basic!(harness::label::<S>("f64x1"), <S as Simd>::f64x1, <Scalar as Simd>::f64x1, true);
                    numred_int!(harness::label::<S>("i32x1"), <S as Simd>::i32x1, <Scalar as Simd>::i32x1);
                    numred_int!(harness::label::<S>("u64x1"), <S as Simd>::u64x1, <Scalar as Simd>::u64x1);
                    signed_ext!(harness::label::<S>("i32x1"), <S as Simd>::i32x1, <Scalar as Simd>::i32x1);
                    signed_ext!(harness::label::<S>("i64x1"), <S as Simd>::i64x1, <Scalar as Simd>::i64x1);
                    pairwise_exact!(harness::label::<S>("i32x1"), <S as Simd>::i32x1, i32);
                    pairwise_exact!(harness::label::<S>("u64x1"), <S as Simd>::u64x1, u64);
                    pairwise_exact_float!(harness::label::<S>("f32x1"), <S as Simd>::f32x1, f32);
                    pairwise_exact_float!(harness::label::<S>("f64x1"), <S as Simd>::f64x1, f64);
                }
                fn reduced() {
                    float_ext!(
                        <S as Simd3A>::f32x3A,
                        <Scalar as Simd3A>::f32x3A,
                        harness::label::<S>("f32x3A")
                    );
                    int_ext!(
                        <S as Simd3A>::i32x3A,
                        <Scalar as Simd3A>::i32x3A,
                        harness::label::<S>("i32x3A")
                    );
                    int_ext!(
                        <S as Simd3A>::u64x3A,
                        <Scalar as Simd3A>::u64x3A,
                        harness::label::<S>("u64x3A")
                    );
                    numred_basic!(
                        harness::label::<S>("i32x3A"),
                        <S as Simd3A>::i32x3A,
                        <Scalar as Simd3A>::i32x3A,
                        false
                    );
                    numred_basic!(
                        harness::label::<S>("f32x3A"),
                        <S as Simd3A>::f32x3A,
                        <Scalar as Simd3A>::f32x3A,
                        true
                    );
                    signed_ext!(
                        harness::label::<S>("i32x3A"),
                        <S as Simd3A>::i32x3A,
                        <Scalar as Simd3A>::i32x3A
                    );
                }
            }
        };
    }

    suite!();
}

/// `pairwise_sum` over an odd lane count pairs across the `[lo, hi]` boundary:
/// the pairs run over the concatenation, so the middle one is `lo[2] + hi[0]`.
/// The scalar `ArrayRegister` indexed past `hi` here (C3). The SIMD 3-lane
/// registers are covered by the `pairwise` suite.
#[test]
fn pairwise_sum_odd_lanes_scalar() {
    use thermite::simd::Simd3;

    type I = <Scalar as Simd3>::i32x3;
    let lo = [i32::MAX, 1, 10];
    let hi = [20, -3, 4];
    let got = I::pairwise_sum(harness::make_array::<I>(&lo), harness::make_array::<I>(&hi));
    let c = [lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]];
    let want = [c[0].wrapping_add(c[1]), c[2] + c[3], c[4] + c[5]];
    assert_eq!(I::as_slice(&got), &want[..]);

    type U = <Scalar as Simd3>::u64x3;
    let lo = [1u64, 2, 3];
    let hi = [40u64, 50, u64::MAX];
    let got = U::pairwise_sum(harness::make_array::<U>(&lo), harness::make_array::<U>(&hi));
    let want = [lo[0] + lo[1], lo[2] + hi[0], hi[1].wrapping_add(hi[2])];
    assert_eq!(U::as_slice(&got), &want[..]);
}

/// `ArrayRegister` concat/split between arbitrary `N` and `M` copy as many
/// registers as fit and leave the rest empty. They panicked unless `M == 2N` (C4).
#[test]
fn array_concat_split_any_sizes() {
    use thermite::register::ConcatRegister;
    use thermite::register::array::ArrayRegister;

    macro_rules! check {
        ($n:literal, $m:literal, $lo:expr, $hi:expr => $whole:expr; $v:expr => $slo:expr, $shi:expr) => {{
            type Half = ArrayRegister<i32, $n>;
            type Whole = ArrayRegister<i32, $m>;
            let c = <Whole as ConcatRegister<Half>>::concat(ArrayRegister($lo), ArrayRegister($hi));
            assert_eq!(c.0, $whole, "concat N={} M={}", $n, $m);
            let (lo, hi) = <Whole as ConcatRegister<Half>>::split(ArrayRegister($v));
            assert_eq!((lo.0, hi.0), ($slo, $shi), "split N={} M={}", $n, $m);
        }};
    }

    // M == 2N: the exact case.
    check!(2, 4, [1, 2], [3, 4] => [1, 2, 3, 4]; [1, 2, 3, 4] => [1, 2], [3, 4]);
    // N < M < 2N: `hi` is cut short.
    check!(2, 3, [1, 2], [3, 4] => [1, 2, 3]; [1, 2, 3] => [1, 2], [3, 0]);
    // M > 2N: padded.
    check!(2, 6, [1, 2], [3, 4] => [1, 2, 3, 4, 0, 0]; [1, 2, 3, 4, 5, 6] => [1, 2], [3, 4]);
    // M < N: only part of `lo` fits.
    check!(3, 2, [1, 2, 3], [4, 5, 6] => [1, 2]; [1, 2] => [1, 2, 0], [0, 0, 0]);
}
