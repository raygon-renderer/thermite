//! `AutoDiffJet`: multivariate AD by nesting jets.
//!
//! The point of these tests is the MIXED partials. A tower that only got the
//! pure-derivative axes right would pass a naive check while being useless for
//! the thing this module exists to provide.

use thermite::math::TranscendentalMath;
use thermite::prelude::*;
use thermite_jet::ad::{AutoDiffJet, Expansion, Jet1, Jet2, Jet3, Jet4};
use thermite_jet::{NestedJet, TaylorJet};

type S = Vector<f64>;

#[track_caller]
fn close(a: f64, b: f64, what: &str) {
    let tol = 1e-11 * b.abs().max(1.0);
    assert!((a - b).abs() <= tol, "{what}: {a} != {b}");
}

#[test]
fn vars_is_derived_from_the_type() {
    assert_eq!(<Jet1<S, 5> as NestedJet>::VARS, 1);
    assert_eq!(<Jet2<S, 5> as NestedJet>::VARS, 2);
    assert_eq!(<Jet3<S, 5> as NestedJet>::VARS, 3);
    assert_eq!(<Jet4<S, 5> as NestedJet>::VARS, 4);
    assert_eq!(<S as NestedJet>::VARS, 0);
    // Nesting depth is independent of the coefficient count.
    assert_eq!(<Jet3<S, 2> as NestedJet>::VARS, 3);
}

#[test]
fn slot_count_is_the_tensor_product() {
    assert_eq!(size_of::<Jet2<S, 3>>() / size_of::<S>(), 9);
    assert_eq!(size_of::<Jet3<S, 3>>() / size_of::<S>(), 27);
    assert_eq!(size_of::<Jet4<S, 2>>() / size_of::<S>(), 16);
}

#[test]
fn three_variables_give_every_mixed_partial() {
    // f(x, y, z) = x^2 * y * z
    let (x, y, z) = (1.5_f64, 2.0_f64, 5.0_f64);
    let r: Expansion<Jet3<S, 4>, 3> =
        (|a: Jet3<S, 4>, b, c| a * a * b * c).ad_jet([S::splat(x), S::splat(y), S::splat(z)]);

    let d = |idx: [usize; 3]| r.partial(idx).extract::<0>();

    close(r.value().extract::<0>(), x * x * y * z, "f");
    close(d([1, 0, 0]), 2.0 * x * y * z, "df/dx");
    close(d([0, 1, 0]), x * x * z, "df/dy");
    close(d([0, 0, 1]), x * x * y, "df/dz");
    close(d([2, 0, 0]), 2.0 * y * z, "d2f/dx2");
    // Mixed partial named by multi-index.
    close(d([2, 1, 0]), 2.0 * z, "d3f/dx2 dy");
    close(d([1, 1, 0]), 2.0 * x * z, "d2f/dx dy");
    close(d([2, 1, 1]), 2.0, "d4f/dx2 dy dz");
    // Past the degree in x, and in a variable the term does not contain.
    close(d([3, 0, 0]), 0.0, "d3f/dx3 vanishes");
    close(d([0, 2, 0]), 0.0, "d2f/dy2 vanishes");
}

#[test]
fn gradient_matches_the_first_order_partials() {
    let (x, y, z) = (0.7_f64, 1.3_f64, 2.1_f64);
    let r: Expansion<Jet3<S, 3>, 3> =
        (|a: Jet3<S, 3>, b, c| a * b + b * c + a * c).ad_jet([S::splat(x), S::splat(y), S::splat(z)]);

    let g = r.gradient();
    close(g[0].extract::<0>(), y + z, "df/dx");
    close(g[1].extract::<0>(), x + z, "df/dy");
    close(g[2].extract::<0>(), x + y, "df/dz");

    // gradient() must agree with partial() on the same indices.
    close(
        g[0].extract::<0>(),
        r.partial([1, 0, 0]).extract::<0>(),
        "grad vs partial x",
    );
    close(
        g[1].extract::<0>(),
        r.partial([0, 1, 0]).extract::<0>(),
        "grad vs partial y",
    );
}

#[test]
fn coefficient_is_normalized_and_partial_is_not() {
    // f(x) = x^4 in one variable: c_k = f^(k)/k!, so c_2 = 12x^2/2 = 6x^2
    // while the raw second derivative is 12x^2.
    let x = 1.5_f64;
    let r: Expansion<Jet1<S, 5>, 1> = (|a: Jet1<S, 5>| a * a * a * a).ad_jet([S::splat(x)]);

    close(r.coefficient([2]).extract::<0>(), 6.0 * x * x, "normalized c_2");
    close(r.partial([2]).extract::<0>(), 12.0 * x * x, "raw d2f/dx2");
    close(r.partial([3]).extract::<0>(), 24.0 * x, "raw d3f/dx3");
    close(r.partial([4]).extract::<0>(), 24.0, "raw d4f/dx4");
}

#[test]
fn works_through_the_transcendental_surface() {
    // f(x, y) = exp(x*y):  d2f/dx dy = (1 + xy) e^{xy}, d2f/dx2 = y^2 e^{xy}
    fn kernel<V: FloatVector + TranscendentalMath>(x: V, y: V) -> V {
        (x * y).exp()
    }

    let (x, y) = (0.7_f64, 1.3_f64);
    let r: Expansion<Jet2<S, 4>, 2> = kernel.ad_jet([S::splat(x), S::splat(y)]);
    let e = (x * y).exp();
    let d = |idx: [usize; 2]| r.partial(idx).extract::<0>();

    close(d([0, 0]), e, "f");
    close(d([1, 0]), y * e, "df/dx");
    close(d([1, 1]), (1.0 + x * y) * e, "d2f/dx dy");
    close(d([2, 0]), y * y * e, "d2f/dx2");
    // d3f/dx2 dy = (2y + x y^2) e^{xy}
    close(d([2, 1]), (2.0 * y + x * y * y) * e, "d3f/dx2 dy");
}

#[test]
fn four_variables() {
    // f = w*x*y*z, whose only nonvanishing fourth derivative is the fully
    // mixed one.
    let (w, x, y, z) = (2.0_f64, 3.0_f64, 5.0_f64, 7.0_f64);
    let r: Expansion<Jet4<S, 2>, 4> =
        (|a: Jet4<S, 2>, b, c, d| a * b * c * d).ad_jet([S::splat(w), S::splat(x), S::splat(y), S::splat(z)]);

    let d = |idx: [usize; 4]| r.partial(idx).extract::<0>();
    close(d([0, 0, 0, 0]), w * x * y * z, "f");
    close(d([1, 0, 0, 0]), x * y * z, "df/dw");
    close(d([1, 1, 0, 0]), y * z, "d2f/dw dx");
    close(d([1, 1, 1, 1]), 1.0, "d4f/dw dx dy dz");
}

#[test]
fn scalar_element_types_work_too() {
    // No SIMD anywhere: the base case is plain f64.
    let r: Expansion<Jet2<f64, 3>, 2> = (|a: Jet2<f64, 3>, b| a * a * b).ad_jet([2.0, 3.0]);
    close(r.value(), 12.0, "f = x^2 y");
    close(r.partial([1, 0]), 12.0, "df/dx = 2xy");
    close(r.partial([2, 1]), 2.0, "d3f/dx2 dy");
}

#[test]
fn lanes_stay_independent() {
    // The whole point of the SoA layout: each lane is its own problem.
    let xs = S::new([1.0; <S as GenericVector>::LANES]);
    let r: Expansion<Jet2<S, 3>, 2> = (|a: Jet2<S, 3>, b| a * a * b).ad_jet([xs, xs + S::ONE]);
    // Every lane seeded identically, so every lane agrees.
    let p = r.partial([2, 1]);
    for i in 0..<S as GenericVector>::LANES {
        close(p.extractv(i), 2.0, "d3f/dx2 dy per lane");
    }
}

#[test]
fn expansion_round_trips_through_its_jet() {
    let r: Expansion<Jet2<S, 3>, 2> = (|a: Jet2<S, 3>, b| a + b).ad_jet([S::splat(1.0), S::splat(2.0)]);

    // The escape hatch has to give back exactly what the wrapper holds.
    let inner: &Jet2<S, 3> = r.jet();
    close(
        inner.coefficient(1).coefficient(0).extract::<0>(),
        r.coefficient([1, 0]).extract::<0>(),
        "jet() agrees with coefficient()",
    );
    let owned = r.into_jet();
    close(
        owned.coefficient(0).coefficient(0).extract::<0>(),
        3.0,
        "into_jet value",
    );
}

#[test]
fn nested_variable_past_the_depth_seeds_a_constant() {
    // Differentiating by a variable the tower does not carry is zero, not a
    // panic, the same convention as an absent term.
    let j = <Jet2<S, 3> as NestedJet>::nested_variable(S::splat(2.0), 5);
    let e: Expansion<Jet2<S, 3>, 2> = Expansion::from_jet(j);
    close(e.value().extract::<0>(), 2.0, "value survives");
    close(e.partial([1, 0]).extract::<0>(), 0.0, "no variable seeded");
    close(e.partial([0, 1]).extract::<0>(), 0.0, "no variable seeded");
}

#[test]
fn agrees_with_a_hand_built_tower() {
    // The generic machinery must produce exactly what manual nesting does.
    let (x, y) = (1.25_f64, 0.75_f64);
    let auto: Expansion<Jet2<S, 4>, 2> = (|a: Jet2<S, 4>, b| (a * b + a).sqrt()).ad_jet([S::splat(x), S::splat(y)]);

    let mx: Jet2<S, 4> = TaylorJet::variable(TaylorJet::constant(S::splat(x)));
    let my: Jet2<S, 4> = TaylorJet::constant(TaylorJet::variable(S::splat(y)));
    let manual = (mx * my + mx).sqrt();

    for i in 0..4 {
        for j in 0..4 {
            assert_eq!(
                auto.coefficient([i, j]).extract::<0>().to_bits(),
                manual.coefficient(i).coefficient(j).extract::<0>().to_bits(),
                "coefficient [{i}][{j}] must be bit-identical to the manual tower",
            );
        }
    }
}
