//! Quadrature problems: infinite ranges (Bailey et al., Boost, mpmath, QuadGK.jl, GSL), and
//! divergent integrals no rule may report as converged. Harness and contract: `common.rs`.
//! References: `ref/infinite.py`.
//!
//! The integrands are written to stay finite far out (no `x^3` overflowing into `inf/inf`), as
//! a careful caller would. `x/sinh x` and the like take their limit at 0, where sinh-sinh puts
//! its centre node.

#[macro_use]
mod common;
use common::*;
use thermite::prelude::*;

include!("tables/infinite.rs");

/// `f(x)/x`-style ratios with the limit 1 at 0.
#[inline(always)]
fn ratio<V: Problem>(x: V, num: V, den: V) -> V {
    x.cmp_eq(V::ZERO).select(V::ONE, num / den)
}

fn integrand<V: Problem>(name: &str) -> Integrand<V> {
    match name {
        "cauchy_half" | "cauchy_line" | "cauchy_tail" | "cauchy_left_tail" => {
            |x, _, _, _| V::ONE / x.mul_add(x, V::ONE)
        }
        "ba12_exp_rsqrt" => |x, _, _, _| (-x).exp() / x.sqrt(),
        "ba13_half_gauss" => |x, _, _, _| (-(x * x * V::HALF)).exp(),
        "ba14_exp_cos" => |x, _, _, _| (-x).exp() * x.cos(),
        "exp_log" => |x, _, _, _| (-x).exp() * x.ln(),
        "rsqrt_1px" => |x, _, _, _| V::ONE / (x.sqrt() * (V::ONE + x)),
        "x_pow_gauss" => |x, _, _, p| x.powf(p[0]) * (-(x * x)).exp(),
        "sin_half_exp" => |x, _, _, _| (x * V::HALF).sin() * (-x).exp() / (x * x.sqrt()),
        "x_sinh_half" | "x_sinh_line" => |x, _, _, _| ratio(x, x, x.sinh()),
        "sech_line" => |x, _, _, _| V::ONE / x.cosh(),
        "cos_cosh_line" => |x, _, _, _| x.cos() / x.cosh(),
        "sin_sinh_line" => |x, _, _, _| ratio(x, x.sin(), x.sinh()),
        "exp_cos20" => |x, _, _, _| (-x).exp() * (k::<V>(20.0) * x).cos(),
        "pow_m11_tail" => |x, _, _, p| x.powf(p[0]),
        "gauss_sin5" => |x, _, _, _| (-(x * x)).exp() * (k::<V>(5.0) * x).sin(),
        // ln(1 + x^3) = 3 ln x + ln(1 + x^-3) past 1.
        "log_rational_inf" => |x, _, _, _| {
            let big = x.cmp_gt(V::ONE);
            let r = V::ONE / x;
            let l = big.select(k::<V>(3.0).mul_add(x.ln(), (r * r * r).ln_1p()), (x * x * x).ln_1p());
            l / x.mul_add(x - V::ONE, V::ONE)
        },
        // x^2/sqrt(e^x - 1) = (x e^{-x/4})^2 / sqrt(1 - e^{-x}).
        "x2_sqrt_expm1" => |x, _, _, _| {
            let t = x * (-(x * k::<V>(0.25))).exp();
            t * t / (-(-x).exp_m1()).sqrt()
        },
        "log_lorentz_inf" => |x, _, _, _| x.ln() / (k::<V>(100.0) * x).mul_add(x, V::ONE),
        "ba15_sinc_half" | "sinc_line" => |x, _, _, _| ratio(x, x.sin(), x),
        "inv_x" | "inv_x_tail" => |x, _, _, _| V::ONE / x,
        "abs_pow_div" => |x, e, o, p| dist(x, e, o, p[1]).powf(p[0]),
        "rsqrt_tail" => |x, _, _, _| V::ONE / x.sqrt(),
        _ => panic!("no integrand {name}"),
    }
}

problem_tests!(integrand);
