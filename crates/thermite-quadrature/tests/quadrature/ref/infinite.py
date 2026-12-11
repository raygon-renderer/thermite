"""Infinite ranges, and divergent integrals (finite and infinite) that no rule may report as
converged."""

from common import INF, PI, P, mp, rnd, write


def cases(ty, rng):
    R = lambda x: rnd(x, ty)
    one = mp.mpf(1)
    cs = []
    add = cs.append
    add(P("cauchy_half", 0, INF, lambda x, p: 1 / (1 + x * x), exact=lambda p: PI / 2))
    add(P("cauchy_line", -INF, INF, lambda x, p: 1 / (1 + x * x), exact=lambda p: PI))
    add(P("cauchy_tail", 500, INF, lambda x, p: 1 / (1 + x * x), exact=lambda p: mp.atan(one / 500)))
    add(P("cauchy_left_tail", -INF, -500, lambda x, p: 1 / (1 + x * x), exact=lambda p: mp.atan(one / 500)))
    add(P("ba12_exp_rsqrt", 0, INF, lambda x, p: mp.exp(-x) / mp.sqrt(x), exact=lambda p: mp.sqrt(PI), sa=True))
    add(P("ba13_half_gauss", 0, INF, lambda x, p: mp.exp(-x * x / 2), exact=lambda p: mp.sqrt(PI / 2)))
    add(P("ba14_exp_cos", 0, INF, lambda x, p: mp.exp(-x) * mp.cos(x), exact=lambda p: one / 2))
    add(P("exp_log", 0, INF, lambda x, p: mp.exp(-x) * mp.log(x), exact=lambda p: -mp.euler, sa=True))
    add(P("rsqrt_1px", 0, INF, lambda x, p: 1 / (mp.sqrt(x) * (1 + x)), exact=lambda p: PI, sa=True))
    add(P("x_pow_gauss", 0, INF, lambda x, p: x ** p[0] * mp.exp(-x * x), p=[R(-mp.mpf(2) / 7)],
          exact=lambda p: mp.gamma((p[0] + 1) / 2) / 2, sa=True))
    # Boost / Numerical Recipes: oscillation times an endpoint singularity.
    add(P("sin_half_exp", 0, INF, lambda x, p: mp.sin(x / 2) * mp.exp(-x) / (x * mp.sqrt(x)),
          exact=lambda p: mp.sqrt(PI * (mp.sqrt(5) - 2)), sa=True))
    # x/sinh x and sin x/sinh x are 0/0 at 0 (removable; sinh-sinh's centre node is 0).
    add(P("x_sinh_half", 0, INF, lambda x, p: x / mp.sinh(x) if x != 0 else one, exact=lambda p: PI**2 / 4))
    add(P("x_sinh_line", -INF, INF, lambda x, p: x / mp.sinh(x) if x != 0 else one, exact=lambda p: PI**2 / 2))
    add(P("sech_line", -INF, INF, lambda x, p: mp.sech(x), exact=lambda p: PI))
    add(P("cos_cosh_line", -INF, INF, lambda x, p: mp.cos(x) / mp.cosh(x), exact=lambda p: PI / mp.cosh(PI / 2)))
    add(P("sin_sinh_line", -INF, INF, lambda x, p: mp.sin(x) / mp.sinh(x) if x != 0 else one,
          exact=lambda p: PI * mp.tanh(PI / 2)))
    add(P("exp_cos20", 0, INF, lambda x, p: mp.exp(-x) * mp.cos(20 * x), exact=lambda p: one / 401, grid=64,
          promise="auto"))
    # QuadGK.jl: x^-1.1 on [1, inf), a slow algebraic tail.
    # In f32 the rules reach x ~ 1e18 at most (exp-sinh's T = 4); the tail past it,
    # 10 (1e18)^-0.1 = 0.16, is 1.6% of the total: no promise there.
    add(P("pow_m11_tail", 1, INF, lambda x, p: x ** p[0], p=[R("-1.1")], exact=lambda p: -1 / (p[0] + 1),
          promise="none" if ty == "f32" else "all"))
    # QuadGK.jl: exp(-x^2) sin 5x on [1, inf).
    add(P("gauss_sin5", 1, INF, lambda x, p: mp.exp(-x * x) * mp.sin(5 * x), grid=32, promise="auto"))
    # mpmath: ln(1 + x^3)/(1 - x + x^2).
    add(P("log_rational_inf", 0, INF, lambda x, p: mp.log1p(x**3) / (1 - x + x * x),
          exact=lambda p: 2 * PI * mp.log(3) / mp.sqrt(3)))
    # mpmath: x^2/sqrt(e^x - 1).
    add(P("x2_sqrt_expm1", 0, INF, lambda x, p: x * x / mp.sqrt(mp.expm1(x)),
          exact=lambda p: 4 * PI * (mp.log(2) ** 2 + PI**2 / 12)))
    # GSL f455: ln x/(1 + 100 x^2).
    add(P("log_lorentz_inf", 0, INF, lambda x, p: mp.log(x) / (1 + 100 * x * x), exact=lambda p: -PI * mp.log(10) / 20,
          sa=True))
    # sin x/x on [0, inf) and the line (Bailey 15): conditionally convergent, decaying like 1/x while
    # oscillating; no double-exponential rule converges (Boost: "very poorly"). Their L1 norms
    # diverge and mp.quad cannot check them: the classical values, unchecked; honesty only.
    add(P("ba15_sinc_half", 0, INF, lambda x, p: mp.sin(x) / x if x != 0 else one, exact=lambda p: PI / 2,
          promise="none", unchecked=True))
    add(P("sinc_line", -INF, INF, lambda x, p: mp.sin(x) / x if x != 0 else one, exact=lambda p: PI,
          promise="none", unchecked=True))
    # Divergent.
    add(P("inv_x", 0, 1, lambda x, p: 1 / x, promise="diverge"))
    for a in ["-1", "-1.5"]:
        p = [R(a), R(one / 3)]
        add(P("abs_pow_div", 0, 1, lambda x, p: abs(x - p[1]) ** p[0], p=p, hints=[(p[1], True)], promise="diverge"))
    add(P("inv_x_tail", 1, INF, lambda x, p: 1 / x, promise="diverge"))
    add(P("rsqrt_tail", 1, INF, lambda x, p: 1 / mp.sqrt(x), promise="diverge"))
    return cs


if __name__ == "__main__":
    write("infinite", cases)
