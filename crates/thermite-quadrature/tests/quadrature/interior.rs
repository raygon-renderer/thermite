//! Quadrature problems: interior kinks, jumps and singularities (Kahaner, Burkardt, GSL/QUADPACK).
//! Harness and contract: `common.rs`. References: `ref/interior.py`.
//!
//! The singular points are formed from the exact offset where the planner makes them a
//! segment end. Elsewhere `x - c` is exact anyway near `c` (Sterbenz).

#[macro_use]
mod common;
use common::*;
use thermite::prelude::*;

include!("tables/interior.rs");

fn integrand<V: Problem>(name: &str) -> Integrand<V> {
    match name {
        "k2_step" => |x, _, _, p| x.cmp_ge(p[0]).select(V::ONE, V::ZERO),
        "k24_floor_exp" => |x, _, _, _| x.exp().floor(),
        "k25_piecewise" => |x, _, _, _| {
            let three = k::<V>(3.0);
            x.cmp_lt(V::ONE)
                .select(x + V::ONE, x.cmp_le(three).select(three - x, k::<V>(2.0)))
        },
        "min_abs_1" => |x, _, _, _| x.abs().min(V::ONE),
        "sign" => |x, _, _, _| x.cmp_ge(V::ZERO).select(V::ONE, -V::ONE),
        "sqrt_abs_half" => |x, e, o, _| dist(x, e, o, -V::HALF).sqrt(),
        "abs_pow_third" | "abs_pow_pi4" => |x, e, o, p| dist(x, e, o, p[1]).powf(p[0]),
        "log_abs" => |x, e, o, p| dist(x, e, o, p[0]).ln(),
        "rsqrt_abs_wide" => |x, _, _, _| V::ONE / x.abs().sqrt(),
        "qagp" => |x, _, _, _| {
            let x2 = x * x;
            x2 * x * ((x2 - V::ONE) * (x2 - k::<V>(2.0))).abs().ln()
        },
        "rsqrt_quadratic" => |x, _, _, _| V::ONE / x.mul_add(x + k::<V>(2.0), -k::<V>(2.0)).abs().sqrt(),
        "trunc_recip" => |x, _, _, p| x.cmp_lt(p[0]).select(V::ONE / (x + k::<V>(2.0)), V::ZERO),
        _ => panic!("no integrand {name}"),
    }
}

problem_tests!(integrand);
