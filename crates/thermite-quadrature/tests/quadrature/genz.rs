//! Quadrature problems: Genz 1984's test families in one dimension, random draws. Harness and
//! contract: `common.rs`. References: `ref/genz.py`.

#[macro_use]
mod common;
use common::*;
use thermite::prelude::*;

include!("tables/genz.rs");

fn integrand<V: Problem>(name: &str) -> Integrand<V> {
    match name {
        "genz_oscillatory" => |x, _, _, p| p[1].mul_add(x, p[0]).cos(),
        "genz_product_peak" => |x, _, _, p| {
            let d = x - p[1];
            V::ONE / d.mul_add(d, p[0])
        },
        "genz_corner_peak" => |x, _, _, p| {
            let t = p[0].mul_add(x, V::ONE);
            V::ONE / (t * t)
        },
        "genz_gaussian" => |x, _, _, p| {
            let t = p[0] * (x - p[1]);
            (-(t * t)).exp()
        },
        "genz_continuous" => |x, e, o, p| (-(p[0] * dist(x, e, o, p[1]))).exp(),
        "genz_discontinuous" => |x, _, _, p| x.cmp_le(p[1]).select((p[0] * x).exp(), V::ZERO),
        _ => panic!("no integrand {name}"),
    }
}

problem_tests!(integrand);
