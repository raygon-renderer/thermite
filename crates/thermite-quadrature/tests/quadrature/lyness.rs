//! Quadrature problems: the Lyness-Kaganove families as Gonnet 2010 uses them (eqs 23-28),
//! random draws. Harness and contract: `common.rs`. References: `ref/lyness.py`.

#[macro_use]
mod common;
use common::*;
use thermite::prelude::*;

include!("tables/lyness.rs");

#[inline(always)]
fn peak<V: Problem>(x: V, w: V, l: V) -> V {
    let d = x - l;
    w / d.mul_add(d, w)
}

fn integrand<V: Problem>(name: &str) -> Integrand<V> {
    match name {
        "lk23_abs_pow" => |x, e, o, p| dist(x, e, o, p[1]).powf(p[0]),
        "lk24_jump_exp" => |x, _, _, p| x.cmp_gt(p[1]).select((p[0] * x).exp(), V::ZERO),
        "lk25_cusp" => |x, e, o, p| (-(p[0] * dist(x, e, o, p[1]))).exp(),
        "lk26_peak" => |x, _, _, p| peak(x, p[0], p[1]),
        "lk27_peaks" => {
            |x, _, _, p| peak(x, p[0], p[1]) + peak(x, p[0], p[2]) + peak(x, p[0], p[3]) + peak(x, p[0], p[4])
        }
        "lk28_chirp" => |x, _, _, p| {
            let d = x - p[1];
            k::<V>(2.0) * p[0] * d * (p[0] * d * d).cos()
        },
        _ => panic!("no integrand {name}"),
    }
}

problem_tests!(integrand);
