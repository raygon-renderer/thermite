//! Quadrature problems: endpoint singularities (Kahaner, Bailey et al., Boost, mpmath, Burkardt).
//! Harness and contract: `common.rs`. References: `ref/endpoint.py`.
//!
//! The offset forms take the distance to a singular end from the exact offset, as a careful
//! caller would. The cases ending in `_plain` evaluate naively at the rounded node.

#[macro_use]
mod common;
use common::*;
use thermite::prelude::*;

include!("tables/endpoint.rs");

/// `1 - x`, exact near 1.
#[inline(always)]
fn to_one<V: Problem>(x: V, e: V, o: V) -> V {
    dist(x, e, o, V::ONE)
}

/// Whether the nearer end is 0.
#[inline(always)]
fn near0<V: Problem>(e: V) -> V::Mask {
    e.cmp_eq(V::ZERO)
}

fn integrand<V: Problem>(name: &str) -> Integrand<V> {
    match name {
        "sqrt" => |x, _, _, _| x.sqrt(),
        "x_sqrt_x" => |x, _, _, _| x * x.sqrt(),
        "rsqrt" => |x, _, _, _| V::ONE / x.sqrt(),
        "log" => |x, _, _, _| x.ln(),
        "log_sq" => |x, _, _, _| x.ln() * x.ln(),
        "sqrt_log" => |x, _, _, _| x.sqrt() * x.ln(),
        "log_rsqrt" => |x, _, _, _| x.ln() / x.sqrt(),
        // ln x ln(1 - x): ln(1 - x) = ln_1p(-x) near 0, ln d near 1 (and ln x = ln_1p(-d)).
        "log_log1m" => |x, e, o, _| {
            let d = to_one(x, e, o);
            near0(e).select(x.ln() * (-x).ln_1p(), (-d).ln_1p() * d.ln())
        },
        "xa_log" => |x, _, _, p| -(x.powf(p[0]) * x.ln()),
        "sqrt_log_inv" => |x, _, _, _| (-x.ln()).sqrt(),
        "weak_log" => |x, _, _, _| {
            let l = x.ln();
            let s = l.mul_add(l, V::ONE);
            l / (s * s)
        },
        // (-ln x)^p: -ln x = -ln_1p(-d) near 1.
        "log_pow" => |x, e, o, p| {
            let d = to_one(x, e, o);
            near0(e).select(-x.ln(), -(-d).ln_1p()).powf(p[0])
        },
        "sin_pow" => |x, _, _, p| x.sin().powf(p[0]),
        "ba6_sqrt_1mt2" => |x, e, o, _| (to_one(x, e, o) * (V::ONE + x)).sqrt(),
        "ba7_sqrt_t_1mt2" => |x, e, o, _| x.sqrt() / (to_one(x, e, o) * (V::ONE + x)).sqrt(),
        // cos x = sin(dlt + (hp - x)) near hp.
        "ba9_log_cos" => |x, e, o, p| near0(e).select(x.cos(), (p[0] - o).sin()).ln(),
        // tan x = 1/tan(dlt + (hp - x)) near hp.
        "ba10_sqrt_tan" => |x, e, o, p| near0(e).select(x.tan(), V::ONE / (p[0] - o).tan()).sqrt(),
        "ba10_sqrt_tan_plain" => |x, _, _, _| x.tan().sqrt(),
        "tan_pow" => |x, e, o, p| near0(e).select(x.tan(), V::ONE / (p[0] - o).tan()).powf(p[1]),
        "x_1mx_pow" => |x, e, o, p| (x / to_one(x, e, o)).powf(p[0]),
        "cos_rsqrt_x1mx" => |x, e, o, _| (k::<V>(4.0) * x).cos() / (x * to_one(x, e, o)).sqrt(),
        "rsqrt_plus_cbrt" => |x, _, _, _| V::ONE / (x.sqrt() + x.cbrt()),
        // On [-1, 1]: 1 + x and 1 - x exact from the offset at their ends.
        "alg_near_pole" => |x, e, o, p| {
            let left = e.cmp_eq(-V::ONE);
            let (l, r) = (left.select(o, V::ONE + x), left.select(V::ONE - x, -o));
            V::ONE / ((l * r).sqrt() * (l + p[0]))
        },
        "atan_x_sqrt" => |x, e, o, _| x.atan() / (x * (to_one(x, e, o) * (V::ONE + x)).sqrt()),
        "x2_quartic" => |x, e, o, _| {
            let x2 = x * x;
            let q = to_one(x, e, o) * (V::ONE + x) * (V::ONE + x2);
            x2 / (x2.mul_add(x2, V::ONE) * q.sqrt())
        },
        // x^2 ln x/((x^2 - 1)(x^4 + 1)): near 1, ln x/(x^2 - 1) = ln_1p(-d)/(-d (1 + x)).
        "log_rational" => |x, e, o, _| {
            let d = to_one(x, e, o);
            let x2 = x * x;
            let r = near0(e).select(x.ln() / (x2 - V::ONE), (-d).ln_1p() / (-d * (V::ONE + x)));
            x2 * r / x2.mul_add(x2, V::ONE)
        },
        _ => panic!("no integrand {name}"),
    }
}

problem_tests!(integrand);
