//! The `N = 1` collapse: `DiagonalJet<V, K, 1>` IS `TaylorJet<V, K + 1>`.
//!
//! One variable, `K` pure derivatives, one shared primal: that is a
//! univariate jet by another name. The two types even agree byte for byte:
//! `TaylorJet` is `[V; K+1]` and `DiagonalJet<_, K, 1>` is `V` followed by
//! `[[V; 1]; K]`, both `repr(C)`.
//!
//! So every shared operation must produce **bit-identical** results, and this
//! file asserts exactly that, with `assert_eq!` on raw bit patterns, never a
//! tolerance. That is what makes this different from the per-column checks in
//! `diagonal.rs`, which compare a column of an `N = 3` jet against a
//! `TaylorJet` within `1e-12`. A tolerance that loose cannot see a changed
//! summation order, but bits can.
//!
//! The value of the check is that these are two independently written
//! implementations of the same recurrences. `TaylorJet` indexes a flat array
//! and `DiagonalJet` walks a column through `coefficient(k, i)`, and their
//! loop nests have been tuned separately and reordered more than once. Any
//! divergence between them is a bug in one of the two, and the collapse
//! identity is the only place in the crate where the correct answer is known
//! to the last bit rather than to a tolerance.

use thermite::math::TranscendentalMath;
use thermite::math::policy::DefaultPolicy;
use thermite::math::specialized::SpecializedCoreMath;
use thermite::prelude::*;
use thermite_jet::{DiagonalJet, TaylorJet};

type S = Vector<f64>;

/// Derivative orders tracked, and the matching `TaylorJet` coefficient count.
const K: usize = 4;
const C: usize = K + 1;

type D = DiagonalJet<S, K, 1>;
type T = TaylorJet<S, C>;

// =====================================================================================
// Bit-exact comparison
// =====================================================================================

fn dbits(d: D, k: usize) -> u64 {
    d.coefficient(k, 0).extract::<0>().to_bits()
}

fn tbits(t: T, k: usize) -> u64 {
    t.coefficient(k).extract::<0>().to_bits()
}

/// Asserts every coefficient agrees to the bit.
#[track_caller]
fn identical(d: D, t: T, what: &str) {
    for k in 0..=K {
        let (a, b) = (dbits(d, k), tbits(t, k));
        assert_eq!(
            a,
            b,
            "{what}: coefficient {k} differs -- diagonal {} ({a:#018x}) vs taylor {} ({b:#018x})",
            f64::from_bits(a),
            f64::from_bits(b),
        );
    }
}

fn dvar(x: f64) -> D {
    D::variable(S::splat(x), 0)
}

fn dconst(x: f64) -> D {
    D::constant(S::splat(x))
}

fn tvar(x: f64) -> T {
    T::variable(S::splat(x))
}

fn tconst(x: f64) -> T {
    T::constant(S::splat(x))
}

/// Runs the same closure over both types and compares. The closure names no
/// concrete type, so it is genuinely the same code on both sides.
macro_rules! both {
    ($name:literal, $x:expr, |$v:ident| $body:expr) => {{
        let x: f64 = $x;
        let d = {
            let $v = dvar(x);
            $body
        };
        let t = {
            let $v = tvar(x);
            $body
        };
        identical(d, t, &format!("{} at x={}", $name, x));
    }};
}

// =====================================================================================
// The collapse itself
// =====================================================================================

#[test]
fn layout_and_order_agree() {
    assert_eq!(size_of::<D>(), size_of::<T>(), "same slot count");
    assert_eq!(align_of::<D>(), align_of::<T>(), "same alignment");
    assert_eq!(D::ORDER, T::ORDER, "same highest derivative order");
    assert_eq!(D::ORDER, K);
    assert_eq!(T::COUNT, C);
}

#[test]
fn seeding_agrees() {
    identical(dvar(2.5), tvar(2.5), "variable");
    identical(dconst(2.5), tconst(2.5), "constant");
    identical(D::ZERO, T::ZERO, "zero");
    identical(D::one(), T::one(), "one");
}

#[test]
fn core_algebra_is_bit_identical() {
    for &(x, y) in &[(1.3_f64, 0.7_f64), (-2.25, 3.5), (0.5, -1.75), (7.0, 7.0)] {
        let (dx, dy) = (dvar(x), dconst(y));
        let (tx, ty) = (tvar(x), tconst(y));

        identical(dx + dy, tx + ty, "add");
        identical(dx - dy, tx - ty, "sub");
        identical(dx * dy, tx * ty, "mul");
        identical(dx / dy, tx / ty, "div");
        identical(-dx, -tx, "neg");

        // Both variables live, so the convolutions run with two full jets
        // rather than against a flat constant.
        let (dy, ty) = (dvar(y), tvar(y));
        identical(dx * dy, tx * ty, "mul, both live");
        identical(dx / dy, tx / ty, "div, both live");

        // A chain deep enough that any per-step divergence compounds.
        identical(
            ((dx * dx + dy) / (dy - dx)) * dx,
            ((tx * tx + ty) / (ty - tx)) * tx,
            "compound expression",
        );
    }
}

#[test]
fn assign_operators_are_bit_identical() {
    let (mut d, mut t) = (dvar(1.5), tvar(1.5));
    let (da, ta) = (dconst(0.75), tconst(0.75));

    d += da;
    t += ta;
    identical(d, t, "add_assign");

    d -= da;
    t -= ta;
    identical(d, t, "sub_assign");

    d *= da;
    t *= ta;
    identical(d, t, "mul_assign");

    d /= da;
    t /= ta;
    identical(d, t, "div_assign");
}

#[test]
fn recip_and_sqrt_recurrences_are_bit_identical() {
    for &x in &[0.25_f64, 1.0, 2.5, 9.0] {
        both!("recip", x, |v| v.rcp());
        both!("sqrt", x, |v| v.sqrt());
        both!("rsqrt", x, |v| v.rsqrt());
        // Through a live expression, so the recurrence sees non-trivial input.
        both!("sqrt of a jet", x, |v| (v * v + v).sqrt());
        both!("recip of a jet", x, |v| (v * v + v).rcp());
    }
}

#[test]
fn transcendental_surface_is_bit_identical() {
    both!("exp", 0.7, |v| v.exp());
    both!("exp2", 0.7, |v| v.exp2());
    both!("exp10", 0.4, |v| v.exp10());
    both!("exp_m1", 0.3, |v| v.exp_m1());
    both!("ln", 1.7, |v| v.ln());
    both!("ln_1p", 0.6, |v| v.ln_1p());
    both!("log2", 1.9, |v| v.log2());
    both!("log10", 2.3, |v| v.log10());
    both!("sin", 0.9, |v| v.sin());
    both!("cos", 0.9, |v| v.cos());
    both!("tan", 0.5, |v| v.tan());
    both!("asin", 0.4, |v| v.asin());
    both!("acos", 0.4, |v| v.acos());
    both!("atan", 0.8, |v| v.atan());
    both!("sinh", 0.6, |v| v.sinh());
    both!("cosh", 0.6, |v| v.cosh());
    both!("tanh", 0.6, |v| v.tanh());
    both!("asinh", 0.6, |v| v.asinh());
    both!("acosh", 1.8, |v| v.acosh());
    both!("atanh", 0.35, |v| v.atanh());
    both!("cbrt", 2.2, |v| v.cbrt());
}

#[test]
fn removable_singularity_family_is_bit_identical() {
    // Both the quotient path and the guarded Maclaurin path near the origin,
    // including the blend boundary itself.
    for &x in &[1.6_f64, 0.7, 0.4, 0.05, 1e-8, 0.0] {
        both!("sinc", x, |v| v.sinc());
        both!("sinhc", x, |v| v.sinhc());
        both!("atanhc", x, |v| v.atanhc());
    }
}

#[test]
fn binary_functions_are_bit_identical() {
    let (x, y) = (1.3_f64, 0.7_f64);
    let (dv, tv) = (dvar(x), tvar(x));

    identical(dv.powf(dconst(y)), tv.powf(tconst(y)), "powf, seeded base");
    identical(
        dconst(x).powf(dvar(y)),
        tconst(x).powf(tvar(y)),
        "powf, seeded exponent",
    );
    identical(dv.powf(dv + dconst(1.0)), tv.powf(tv + tconst(1.0)), "powf, both live");

    // atan2 is the interesting one: its jet is built by integrating a
    // derivative, and `DiagonalJet` has to route that through per-column
    // locals because it cannot hold a shifted jet.
    identical(
        (dv * dv).atan2(dv + dconst(1.0)),
        (tv * tv).atan2(tv + tconst(1.0)),
        "atan2",
    );

    identical(dv.hypot(dconst(y)), tv.hypot(tconst(y)), "hypot");
    identical((dv * dconst(3.0)) % dconst(y), (tv * tconst(3.0)) % tconst(y), "rem");
    identical(
        (dv * dconst(0.25)).mix(dconst(1.0), dv * dv),
        (tv * tconst(0.25)).mix(tconst(1.0), tv * tv),
        "mix",
    );
}

#[test]
fn fma_family_is_bit_identical() {
    let (x, y) = (1.3_f64, 0.7_f64);
    let (dv, tv) = (dvar(x), tvar(x));
    let (da, ta) = (dv + dconst(1.0), tv + tconst(1.0));
    let (db, tb) = (dv * dconst(2.0), tv * tconst(2.0));

    identical(dv.mul_add(da, db), tv.mul_add(ta, tb), "mul_add");
    identical(dv.mul_sub(da, db), tv.mul_sub(ta, tb), "mul_sub");
    identical(dv.nmul_add(da, db), tv.nmul_add(ta, tb), "nmul_add");
    identical(dv.nmul_sub(da, db), tv.nmul_sub(ta, tb), "nmul_sub");
    identical(dv.mul_adde(da, db), tv.mul_adde(ta, tb), "mul_adde");
    identical(dv.nmul_adde(da, db), tv.nmul_adde(ta, tb), "nmul_adde");

    // The primal-addend overrides, whose spellings differ between the two
    // types and were both rewritten for codegen reasons.
    let p = S::splat(y);
    identical(
        dv.mul_add_primal::<DefaultPolicy>(da, p),
        tv.mul_add_primal::<DefaultPolicy>(ta, p),
        "mul_add_primal",
    );
    identical(
        dv.nmul_add_primal::<DefaultPolicy>(da, p),
        tv.nmul_add_primal::<DefaultPolicy>(ta, p),
        "nmul_add_primal",
    );
}

#[test]
fn piecewise_and_sign_ops_are_bit_identical() {
    for &x in &[2.7_f64, -2.7, 0.5, -0.5] {
        both!("floor", x, |v| (v * v).floor());
        both!("ceil", x, |v| (v * v).ceil());
        both!("round", x, |v| (v * v).round());
        both!("trunc", x, |v| (v * v).trunc());
        both!("fract", x, |v| (v * v).fract());
        both!("signum", x, |v| (v * v * v).signum());
        both!("abs", x, |v| (v * v * v).abs());
    }
}

#[test]
fn whole_jet_selection_is_bit_identical() {
    let (da, ta) = (dvar(1.0) * dvar(1.0) * dvar(1.0), tvar(1.0) * tvar(1.0) * tvar(1.0));
    let (db, tb) = (dconst(4.0) * dconst(4.0), tconst(4.0) * tconst(4.0));

    identical(da.min(db), ta.min(tb), "min");
    identical(da.max(db), ta.max(tb), "max");
    identical(db.clamp(dconst(0.0), da), tb.clamp(tconst(0.0), ta), "clamp");

    // The mask comes from the inner vector on both sides, so `select` is
    // moving whole jets rather than blending componentwise.
    let dm = da.value.cmp_lt(db.value);
    let tm = ta.coefficient(0).cmp_lt(tb.coefficient(0));
    identical(dm.select(da, db), tm.select(ta, tb), "select");
}

#[test]
fn generic_kernels_are_bit_identical() {
    /// Names no concrete type: the same monomorphised body runs on both jets.
    fn gaussian_tilt<V: FloatVector + TranscendentalMath>(x: V) -> V {
        (-(x * x)).exp() * (V::ONE + x)
    }

    fn mixed<V: FloatVector + TranscendentalMath>(x: V) -> V {
        (V::ONE + x * x).sqrt() / (V::TWO + x.sin())
    }

    fn log_atan<V: FloatVector + TranscendentalMath>(x: V) -> V {
        (V::ONE + x * x).ln() + x.atan()
    }

    /// A Horner polynomial over jet coefficients, the shape most user code
    /// actually has, and the one that leans hardest on the seeded FMA.
    fn horner<V: FloatVector>(x: V, cs: [V; 5]) -> V {
        let mut acc = V::ONE;
        for c in cs {
            acc = acc.mul_add(x, c);
        }
        acc
    }

    const CS: [f64; 5] = [2.5, -1.25, 0.75, 3.0, -0.5];

    for &x in &[0.25_f64, 0.75, 1.5, 2.5] {
        both!("gaussian_tilt", x, |v| gaussian_tilt(v));
        both!("mixed", x, |v| mixed(v));
        both!("log_atan", x, |v| log_atan(v));

        identical(
            horner(dvar(x), CS.map(dconst)),
            horner(tvar(x), CS.map(tconst)),
            &format!("horner at x={x}"),
        );
    }
}

/// Guards the oracle itself: `identical` must be sensitive to the smallest
/// possible divergence, or the whole file is vacuous. Verified by hand to fail
/// on a 1 ULP primal difference and on a 1e-300 delta in a high coefficient.
/// This keeps the weaker of the two permanently wired up.
#[test]
fn the_comparison_is_actually_sensitive() {
    let x = 1.5_f64;
    let one_ulp_up = f64::from_bits(x.to_bits() + 1);

    let caught = std::panic::catch_unwind(|| {
        identical(dvar(x), tvar(one_ulp_up), "deliberate 1 ULP divergence");
    });
    assert!(caught.is_err(), "the oracle failed to notice a 1 ULP difference");
}
