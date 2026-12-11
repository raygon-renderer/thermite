//! Quadrature problems: peaks and near-poles, the miss-the-peak traps (Kahaner, Gander-Gautschi,
//! Burkardt). Harness and contract: `common.rs`. References: `ref/peaks.py`.

#[macro_use]
mod common;
use common::*;
use thermite::prelude::*;

include!("tables/peaks.rs");

#[inline(always)]
fn sech<V: Problem>(x: V) -> V {
    V::ONE / x.cosh()
}

fn integrand<V: Problem>(name: &str) -> Integrand<V> {
    match name {
        "k23_peak" => |x, _, _, _| {
            let t = k::<V>(230.0).mul_add(x, -k::<V>(30.0));
            V::ONE / t.mul_add(t, V::ONE)
        },
        "k21_sech" => |x, _, _, p| {
            sech(k::<V>(20.0) * (x - p[0])) + sech(k::<V>(400.0) * (x - p[1])) + sech(k::<V>(8000.0) * (x - p[2]))
        },
        "k21_sech_pow" => |x, _, _, p| {
            let s1 = sech(k::<V>(10.0) * (x - p[0]));
            let s2 = sech(k::<V>(100.0) * (x - p[1]));
            let s3 = sech(k::<V>(1000.0) * (x - p[2]));
            let (s2, s3) = (s2 * s2, s3 * s3 * s3);
            s1 * s1 + s2 * s2 + s3 * s3
        },
        "lorentz" => |x, _, _, p| {
            let d = x - p[2];
            p[0] / d.mul_add(d, p[1])
        },
        "k16_lorentz_end" => |x, _, _, p| p[0] / (k::<V>(2500.0) * x).mul_add(x, V::ONE),
        "k14_gauss_end" => |x, _, _, p| p[0] * (-(p[1] * x * x)).exp(),
        "k15_exp_end" => |x, _, _, _| k::<V>(25.0) * (k::<V>(-25.0) * x).exp(),
        _ => panic!("no integrand {name}"),
    }
}

problem_tests!(integrand);
