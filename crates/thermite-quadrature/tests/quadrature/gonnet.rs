//! Quadrature problems: Gonnet 2010's reliability classes at random points (a jump, a kink, a
//! jump in the second derivative, an inverse square root) and Waldvogel's `floor(e^t)` integral,
//! where classical error estimators report false convergence. Harness and contract:
//! `common.rs`. References: `ref/gonnet.py`.

#[macro_use]
mod common;
use common::*;
use thermite::prelude::*;

include!("tables/gonnet.rs");

fn integrand<V: Problem>(name: &str) -> Integrand<V> {
    match name {
        "gonnet_d0" => |x, _, _, p| x.cmp_lt(p[0]).select(V::ZERO, V::ONE),
        "gonnet_d1" => |x, _, _, p| (x - p[0]).max(V::ZERO),
        "gonnet_d2" => |x, _, _, p| {
            let t = (x - p[0]).max(V::ZERO);
            t * t
        },
        "gonnet_s" => |x, e, o, p| V::ONE / dist(x, e, o, p[0]).sqrt(),
        "waldvogel" => |x, _, _, _| x.exp().floor(),
        "gonnet_pow" => |x, e, o, p| dist(x, e, o, p[1]).powf(p[0]),
        _ => panic!("no integrand {name}"),
    }
}

problem_tests!(integrand);
