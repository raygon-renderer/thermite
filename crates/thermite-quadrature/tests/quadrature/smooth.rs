//! Quadrature problems: smooth and analytic integrands (Kahaner, Bailey et al., Boost, Burkardt).
//! Harness and contract: `common.rs`. References: `ref/smooth.py`.

#[macro_use]
mod common;
use common::*;
use thermite::prelude::*;

include!("tables/smooth.rs");

fn integrand<V: Problem>(name: &str) -> Integrand<V> {
    match name {
        "exp" => |x, _, _, _| x.exp(),
        "inv_1px4" => |x, _, _, _| V::ONE / (x * x).mul_add(x * x, V::ONE),
        "sin_rational" => |x, _, _, p| k::<V>(2.0) / (k::<V>(2.0) + (p[0] * x).sin()),
        "k5_poles" => |x, _, _, p| V::ONE / ((x * x + V::ONE) * (x * x) + p[0]),
        "k20_poles" => |x, _, _, p| V::ONE / x.mul_add(x, p[0]),
        "inv_1px" => |x, _, _, _| V::ONE / (V::ONE + x),
        "inv_1pexp" => |x, _, _, _| V::ONE / (V::ONE + x.exp()),
        "x_expm1" => |x, _, _, _| x / x.exp_m1(),
        "ba1_t_log1p" => |x, _, _, _| x * x.ln_1p(),
        "ba2_t2_atan" => |x, _, _, _| x * x * x.atan(),
        "ba3_exp_cos" => |x, _, _, _| x.exp() * x.cos(),
        "ba4_ahmed" => |x, _, _, _| {
            let s = x.mul_add(x, k::<V>(2.0)).sqrt();
            s.atan() / (x.mul_add(x, V::ONE) * s)
        },
        "runge" => |x, _, _, _| V::ONE / (k::<V>(25.0) * x).mul_add(x, V::ONE),
        "exp_cos_periodic" => |x, _, _, _| x.cos().exp(),
        "boost_wild" => |x, _, _, _| {
            let two = k::<V>(2.0);
            x * (two * (two * (two * (two * x).exp()).sin()).exp()).sin()
        },
        "k4_early_term" => |x, _, _, p| p[0] * x.cosh() - x.cos(),
        "cancel_poly" => |x, _, _, p| {
            let t = k::<V>(10.0) * x;
            (t - V::ONE) * (t - p[0]) * (t - p[1]) * (t - p[2])
        },
        "log1p_x2" => |x, _, _, _| (x * x).ln_1p() / (x * x),
        "gauss_bump" => |x, _, _, _| {
            let d = x - k::<V>(0.75);
            (-(k::<V>(9.0) * d * d)).exp()
        },
        "atan_rational" => |x, _, _, _| x.atan() / (x * x.mul_add(x, V::ONE)),
        _ => panic!("no integrand {name}"),
    }
}

problem_tests!(integrand);
