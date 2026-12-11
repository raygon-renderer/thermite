//! Composite towers: jets whose value type is itself a composite.
//!
//! The original case is `TaylorJet<Dual<V, M>, C>`, which tracks order `C - 1`
//! in ONE parameter while carrying a first-order gradient in `M` others. Both
//! axes have to be right simultaneously, and the cross terms (derivative of a
//! high-order coefficient with respect to a parameter) are the part a broken
//! tower gets wrong while still looking plausible on each axis alone.
//!
//! # What nests, and in which direction
//!
//! `JetValue` is implemented for `Dual` and for BOTH jet types, so every
//! combination below compiles and is exercised here:
//!
//! ```text
//! DiagonalJet<Dual<V, M>, K, N>      TaylorJet<TaylorJet<V, C1>, C2>
//! TaylorJet<Dual<V, M>, C>           DiagonalJet<TaylorJet<V, C>, K, N>
//!                                    TaylorJet<DiagonalJet<V, K, N>, C>
//! ```
//!
//! The REVERSE does not compile: `Dual<TaylorJet<..>, M>` needs
//! `TaylorJet: DualValue`, and no such impl exists. That is not a gap to be
//! filled reflexively: `Dual<Jet>` and `Jet<Dual>` carry the same
//! information transposed, so the existing direction already covers it.
//! `Complex`, `Compensated` and `Interval` have no `JetValue` impl either, so
//! they cannot currently be a jet's value type at all.
//!
//! Compiling proves nothing about derivative correctness here. A mechanical
//! composite impl can return plausible zeros without panicking. Every tower below is
//! therefore checked against closed-form derivatives, cross terms included.

#![cfg(feature = "dual")]

use thermite::math::TranscendentalMath;
use thermite::prelude::*;
use thermite_dual::Dual;
use thermite_jet::{DiagonalJet, TaylorJet};

type S = Vector<f64>;
const C: usize = 5; // order 4 in t
const M: usize = 2; // gradient in two parameters
type D = Dual<S, M>;
type Tower = TaylorJet<D, C>;

#[track_caller]
fn close(a: f64, b: f64, what: &str) {
    let tol = 1e-11 * b.abs().max(1.0);
    assert!((a - b).abs() <= tol, "{what}: {a} != {b}");
}

/// `c_k`'s value, and its gradient with respect to parameter `p`.
fn coeff_value(j: Tower, k: usize) -> f64 {
    j.coefficient(k).re.extract::<0>()
}

fn coeff_grad(j: Tower, k: usize, p: usize) -> f64 {
    j.coefficient(k).dual[p].extract::<0>()
}

/// Seeds `t` as the jet variable, holding `a` and `b` as dual parameters.
fn seed(t: f64, a: f64, b: f64) -> (Tower, Tower, Tower) {
    let jt = TaylorJet::variable(D::constant(S::splat(t)));
    let ja = TaylorJet::constant(D::variable(S::splat(a), 0));
    let jb = TaylorJet::constant(D::variable(S::splat(b), 1));
    (jt, ja, jb)
}

#[test]
fn tower_tracks_order_in_t_and_gradient_in_parameters() {
    // f(t) = a*t^3 + b*t
    //   d/dt   = 3a t^2 + b        d2/dt2 = 6a t       d3/dt3 = 6a
    // and with respect to the parameters:
    //   df/da = t^3,  df/db = t
    //   d/da of (d/dt f) = 3t^2,  d/db of (d/dt f) = 1
    let (t, a, b) = (1.5_f64, 2.0_f64, -0.75_f64);
    let (jt, ja, jb) = seed(t, a, b);
    let f = ja * jt * jt * jt + jb * jt;

    // The t axis: un-normalized derivatives are k! * c_k.
    close(coeff_value(f, 0), a * t * t * t + b * t, "f");
    close(coeff_value(f, 1), 3.0 * a * t * t + b, "df/dt");
    close(2.0 * coeff_value(f, 2), 6.0 * a * t, "d2f/dt2");
    close(6.0 * coeff_value(f, 3), 6.0 * a, "d3f/dt3");

    // The parameter axis, on the value.
    close(coeff_grad(f, 0, 0), t * t * t, "df/da");
    close(coeff_grad(f, 0, 1), t, "df/db");

    // The cross terms: parameter gradient OF a higher t-coefficient. This is
    // what a tower that only got one axis right would miss.
    close(coeff_grad(f, 1, 0), 3.0 * t * t, "d/da of df/dt");
    close(coeff_grad(f, 1, 1), 1.0, "d/db of df/dt");
    close(2.0 * coeff_grad(f, 2, 0), 6.0 * t, "d/da of d2f/dt2");
    close(2.0 * coeff_grad(f, 2, 1), 0.0, "d/db of d2f/dt2");
}

#[test]
fn tower_runs_a_generic_transcendental_kernel() {
    /// Names no concrete type and knows nothing about jets or duals.
    fn damped<V: FloatVector + TranscendentalMath>(t: V, k: V) -> V {
        (-(k * t)).exp()
    }

    // f(t) = exp(-k t): d^n/dt^n = (-k)^n exp(-k t), and df/dk = -t exp(-k t).
    let (t, k) = (0.8_f64, 1.3_f64);
    let jt = TaylorJet::<D, C>::variable(D::constant(S::splat(t)));
    let jk = TaylorJet::<D, C>::constant(D::variable(S::splat(k), 0));

    let f = damped(jt, jk);
    let e = (-k * t).exp();

    let mut fact = 1.0;
    for n in 0..C {
        if n > 0 {
            fact *= n as f64;
        }
        close(
            fact * coeff_value(f, n),
            (-k).powi(n as i32) * e,
            &format!("d{n}f/dt{n}"),
        );
    }

    // Parameter gradient of the value: d/dk exp(-k t) = -t exp(-k t)
    close(coeff_grad(f, 0, 0), -t * e, "df/dk");
    // ...and of the first t-derivative: d/dk [-k exp(-kt)] = -exp(-kt) + k t exp(-kt)
    close(coeff_grad(f, 1, 0), -e + k * t * e, "d/dk of df/dt");
}

#[test]
fn tower_primal_agrees_with_a_plain_jet() {
    // With every parameter held constant, the tower's t axis must reproduce a
    // plain TaylorJet exactly.
    let t = 1.1_f64;
    let jt = TaylorJet::<D, C>::variable(D::constant(S::splat(t)));
    let tower = (jt * jt + TaylorJet::constant(D::constant(S::splat(1.0)))).sqrt();

    let pt = TaylorJet::<S, C>::variable(S::splat(t));
    let plain = (pt * pt + TaylorJet::constant(S::splat(1.0))).sqrt();

    for k in 0..C {
        close(
            coeff_value(tower, k),
            plain.coefficient(k).extract::<0>(),
            &format!("tower vs plain coeff {k}"),
        );
        // No parameter was seeded, so every gradient must be identically zero.
        close(coeff_grad(tower, k, 0), 0.0, &format!("unseeded gradient {k}"));
    }
}

// =====================================================================================
// DiagonalJet<Dual<V, M>, K, N>: N axes of pure derivatives, each coefficient
// carrying a gradient in M parameters.
// =====================================================================================

const DK: usize = 2;
const DN: usize = 2;
type DiagTower = DiagonalJet<D, DK, DN>;

#[test]
fn diagonal_tower_tracks_both_axes_and_their_cross_terms() {
    // f(x, y; a, b) = a*x^3 + b*y^2, x on axis 0, y on axis 1,
    // a as parameter 0 and b as parameter 1.
    let (x, y, a, b) = (1.5_f64, 2.0_f64, 3.0_f64, -0.5_f64);

    let jx: DiagTower = DiagonalJet::variable(D::constant(S::splat(x)), 0);
    let jy: DiagTower = DiagonalJet::variable(D::constant(S::splat(y)), 1);
    let ja: DiagTower = DiagonalJet::constant(D::variable(S::splat(a), 0));
    let jb: DiagTower = DiagonalJet::constant(D::variable(S::splat(b), 1));

    let f = ja * jx * jx * jx + jb * jy * jy;

    // `derivative()` exists only for scalar element types (it scales by `k!`
    // as a scalar), so composite towers read normalized coefficients and
    // un-normalize by hand.
    let fact = |k: usize| (1..=k).map(|n| n as f64).product::<f64>();
    let raw = |k: usize, i: usize| f.coefficient(k, i).re.extract::<0>() * fact(k);
    let raw_grad = |k: usize, i: usize, p: usize| f.coefficient(k, i).dual[p].extract::<0>() * fact(k);

    // The pure-derivative axis, values first.
    close(raw(0, 0), a * x * x * x + b * y * y, "f");
    close(raw(1, 0), 3.0 * a * x * x, "df/dx");
    close(raw(2, 0), 6.0 * a * x, "d2f/dx2");
    close(raw(1, 1), 2.0 * b * y, "df/dy");
    close(raw(2, 1), 2.0 * b, "d2f/dy2");

    // The cross terms: parameter gradient OF each pure derivative. A tower that
    // got only one axis right would still pass everything above.
    close(raw_grad(1, 0, 0), 3.0 * x * x, "d/da of df/dx");
    close(raw_grad(2, 0, 0), 6.0 * x, "d/da of d2f/dx2");
    close(raw_grad(1, 1, 1), 2.0 * y, "d/db of df/dy");

    // ...and the terms that must be ZERO, which is where a tower that simply
    // broadcasts a gradient everywhere would fail.
    close(raw_grad(1, 0, 1), 0.0, "d/db of df/dx must vanish");
    close(raw_grad(1, 1, 0), 0.0, "d/da of df/dy must vanish");
}

#[test]
fn diagonal_tower_runs_a_generic_transcendental_kernel() {
    fn damped<V: FloatVector + TranscendentalMath>(t: V, k: V) -> V {
        (-(k * t)).exp()
    }

    // f(t) = exp(-k t) seeded on axis 0, with k as dual parameter 0.
    let (t, k) = (0.8_f64, 1.3_f64);
    let jt: DiagTower = DiagonalJet::variable(D::constant(S::splat(t)), 0);
    let jk: DiagTower = DiagonalJet::constant(D::variable(S::splat(k), 0));

    let f = damped(jt, jk);
    let e = (-k * t).exp();

    // c_1 == df/dt (1! = 1), while c_2 needs the 2! factor.
    close(f.coefficient(1, 0).re.extract::<0>(), -k * e, "df/dt");
    close(2.0 * f.coefficient(2, 0).re.extract::<0>(), k * k * e, "d2f/dt2");
    // d/dk of df/dt = d/dk[-k e^{-kt}] = -e + k t e
    close(
        f.coefficient(1, 0).dual[0].extract::<0>(),
        -e + k * t * e,
        "d/dk of df/dt",
    );
}

// =====================================================================================
// TaylorJet<TaylorJet<V, C1>, C2>: a jet of jets is a genuine BIVARIATE
// expansion, mixed partials included, which is the thing DiagonalJet cannot do.
// =====================================================================================

const CS: usize = 3; // order 2 in s
const CT: usize = 4; // order 3 in t
type Bivariate = TaylorJet<TaylorJet<S, CS>, CT>;

#[test]
fn jet_of_jets_recovers_mixed_partials() {
    // f(s, t) = s^2 * t^3, expanded about (s, t) = (2, 3).
    // Outer index is t, inner is s, so coefficient [i][j] is
    // (1/i!)(1/j!) * d^{i+j}f / dt^i ds^j.
    let (s, t) = (2.0_f64, 3.0_f64);

    let js: Bivariate = TaylorJet::constant(TaylorJet::variable(S::splat(s)));
    let jt: Bivariate = TaylorJet::variable(TaylorJet::constant(S::splat(t)));

    let f = js * js * jt * jt * jt;
    let at = |i: usize, j: usize| f.coefficient(i).coefficient(j).extract::<0>();

    close(at(0, 0), s * s * t * t * t, "f");
    close(at(1, 0), 3.0 * s * s * t * t, "df/dt");
    close(at(0, 1), 2.0 * s * t * t * t, "df/ds");

    // The mixed partials, which are the whole point.
    // d2f/dtds = 6 s t^2, normalized by 1!*1!
    close(at(1, 1), 6.0 * s * t * t, "d2f/dt ds");
    // d3f/dt ds2 = 6 t^2, normalized by 1! * 2!
    close(at(1, 2), 6.0 * t * t / 2.0, "d3f/dt ds2");
    // d5f/dt3 ds2 = 12, normalized by 3! * 2! = 12  =>  exactly 1
    close(at(3, 2), 1.0, "d5f/dt3 ds2");

    // d4f/dt2 ds2 = 12t, normalized by 2! * 2! = 4.
    close(at(2, 2), 3.0 * t, "d4f/dt2 ds2");
    // d2f/ds2 = 2t^3, normalized by 2! -> t^3.
    close(at(0, 2), t * t * t, "d2f/ds2 normalized");
    close(at(2, 0), 3.0 * s * s * t, "d2f/dt2 normalized");
}

#[test]
fn jet_of_jets_agrees_with_a_plain_jet_when_only_one_axis_is_seeded() {
    // With s held constant the outer axis must reproduce a plain TaylorJet.
    let t = 1.1_f64;
    let jt: Bivariate = TaylorJet::variable(TaylorJet::constant(S::splat(t)));
    let tower = (jt * jt + TaylorJet::constant(TaylorJet::constant(S::splat(1.0)))).sqrt();

    let plain = (TaylorJet::<S, CT>::variable(S::splat(t)) + TaylorJet::ZERO)
        .mul_add(TaylorJet::variable(S::splat(t)), TaylorJet::constant(S::splat(1.0)))
        .sqrt();

    for i in 0..CT {
        close(
            tower.coefficient(i).coefficient(0).extract::<0>(),
            plain.coefficient(i).extract::<0>(),
            &format!("tower vs plain, t-coefficient {i}"),
        );
        // Nothing seeded s, so every s-derivative must be identically zero.
        for j in 1..CS {
            close(
                tower.coefficient(i).coefficient(j).extract::<0>(),
                0.0,
                &format!("unseeded s-derivative [{i}][{j}]"),
            );
        }
    }
}

// =====================================================================================
// The two jet-inside-jet cross combinations, checked for correctness rather
// than merely for compiling.
// =====================================================================================

#[test]
fn diagonal_of_taylor_keeps_the_axes_independent() {
    // DiagonalJet<TaylorJet<..>>: each diagonal coefficient is itself a jet in
    // an independent variable u.
    type Inner = TaylorJet<S, 3>;
    type Outer = DiagonalJet<Inner, 2, 2>;

    let (x, u) = (1.5_f64, 2.0_f64);
    let jx: Outer = DiagonalJet::variable(Inner::constant(S::splat(x)), 0);
    let ju: Outer = DiagonalJet::constant(Inner::variable(S::splat(u)));

    // f = x^2 * u, so df/dx = 2xu and d/du of that is 2x.
    let f = jx * jx * ju;

    // Normalized on BOTH axes: [k][m] is (1/k!)(1/m!) d^{k+m}f / dx^k du^m.
    let fact = |k: usize| (1..=k).map(|n| n as f64).product::<f64>();
    let at = |k: usize, i: usize, m: usize| f.coefficient(k, i).coefficient(m).extract::<0>() * fact(k) * fact(m);
    close(at(0, 0, 0), x * x * u, "f");
    close(at(1, 0, 0), 2.0 * x * u, "df/dx");
    close(at(1, 0, 1), 2.0 * x, "d/du of df/dx");
    close(at(2, 0, 0), 2.0 * u, "d2f/dx2");
    close(at(2, 0, 1), 2.0, "d/du of d2f/dx2");
    // Axis 1 was never seeded.
    close(at(1, 1, 0), 0.0, "unseeded axis 1");
}

#[test]
fn taylor_of_diagonal_keeps_the_axes_independent() {
    type Inner = DiagonalJet<S, 2, 2>;
    type Outer = TaylorJet<Inner, 3>;

    let (t, x) = (1.5_f64, 2.0_f64);
    let jt: Outer = TaylorJet::variable(Inner::constant(S::splat(t)));
    let jx: Outer = TaylorJet::constant(Inner::variable(S::splat(x), 0));

    // f = t^2 * x, so df/dt = 2tx and d/dx of that is 2t.
    let f = jt * jt * jx;

    let fact = |k: usize| (1..=k).map(|n| n as f64).product::<f64>();
    let at = |m: usize, k: usize| f.coefficient(m).coefficient(k, 0).extract::<0>() * fact(m) * fact(k);
    close(at(0, 0), t * t * x, "f");
    close(at(1, 0), 2.0 * t * x, "df/dt");
    close(at(1, 1), 2.0 * t, "d/dx of df/dt");
    close(at(2, 0), 2.0 * x, "d2f/dt2");
}

#[test]
fn three_deep_nesting_recovers_a_trivariate_mixed_partial() {
    // Nesting is not limited to two variables: TaylorJet three deep is a full
    // trivariate expansion. Order 1 in each is enough to pin the mixed term.
    type L1 = TaylorJet<S, 2>; // innermost: r
    type L2 = TaylorJet<L1, 2>; // middle:    q
    type L3 = TaylorJet<L2, 2>; // outer:     p

    let (p, q, r) = (2.0_f64, 3.0_f64, 5.0_f64);

    let jp: L3 = TaylorJet::variable(L2::constant(L1::constant(S::splat(p))));
    let jq: L3 = TaylorJet::constant(L2::variable(L1::constant(S::splat(q))));
    let jr: L3 = TaylorJet::constant(L2::constant(L1::variable(S::splat(r))));

    // f = p*q*r, whose only nonzero third derivative is d3f/dp dq dr = 1.
    let f = jp * jq * jr;
    let at = |i: usize, j: usize, k: usize| f.coefficient(i).coefficient(j).coefficient(k).extract::<0>();

    close(at(0, 0, 0), p * q * r, "f");
    close(at(1, 0, 0), q * r, "df/dp");
    close(at(0, 1, 0), p * r, "df/dq");
    close(at(0, 0, 1), p * q, "df/dr");
    close(at(1, 1, 0), r, "d2f/dp dq");
    close(at(1, 0, 1), q, "d2f/dp dr");
    close(at(0, 1, 1), p, "d2f/dq dr");
    close(at(1, 1, 1), 1.0, "d3f/dp dq dr -- the fully mixed term");
}
