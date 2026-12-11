//! Quadrature problems: oscillatory integrands (Kahaner, QuadGK.jl, Burkardt, GSL/QUADPACK).
//! Harness and contract: `common.rs`. References: `ref/oscillatory.py`.

#[macro_use]
mod common;
use common::*;
use thermite::prelude::*;

include!("tables/oscillatory.rs");

fn integrand<V: Problem>(name: &str) -> Integrand<V> {
    match name {
        "k13_sinc" => |x, _, _, p| (p[0] * x).sin() / (p[1] * x),
        "k17_sinc_sq" => |x, _, _, p| {
            let t = p[0] * x;
            let s = t.sin() / t;
            k::<V>(50.0) * s * s
        },
        "k22_osc" => |x, _, _, p| p[0] * x * (p[1] * x).sin() * (p[2] * x).cos(),
        "k18_phase" => |x, _, _, _| {
            let (two, three) = (k::<V>(2.0), k::<V>(3.0));
            let (s1, c1) = (x.sin(), x.cos());
            let (s2, c2) = ((two * x).sin(), (two * x).cos());
            let c3 = (three * x).cos();
            (c1 + three * s1 + two * c2 + three * s2 + three * c3).cos()
        },
        "chirp_33" => |x, _, _, _| k::<V>(33.0).mul_add(x, k::<V>(5.0) * (k::<V>(20.0) * x).cos()).sin(),
        "cos_200" => |x, _, _, _| (k::<V>(200.0) * x).cos(),
        "sin_recip" => |x, _, _, _| (V::ONE / x).sin() / x,
        "exp_sin50" => |x, _, _, _| (-x).exp() * (k::<V>(50.0) * x).sin(),
        "log_sin" => |x, _, _, p| x.ln() * (p[0] * x).sin(),
        "cos_8sin" => |x, _, _, _| (k::<V>(8.0) * x.sin()).cos(),
        "multi_cos" => |x, _, _, p| {
            x.cos() + k::<V>(5.0) * (p[0] * x).cos() - k::<V>(2.0) * (k::<V>(2.0) * x).cos()
                + k::<V>(5.0) * (p[1] * x).cos()
                + k::<V>(7.0) * (k::<V>(9.0) * x).cos()
        },
        _ => panic!("no integrand {name}"),
    }
}

problem_tests!(integrand);
