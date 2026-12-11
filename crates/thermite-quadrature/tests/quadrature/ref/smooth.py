"""Smooth and analytic integrands: every rule should converge, except the hard ones."""

from common import PI, P, mp, rnd, write


def cases(ty, rng):
    R = lambda x: rnd(x, ty)
    cs = []
    add = cs.append
    add(P("exp", 0, 1, lambda x, p: mp.exp(x), exact=lambda p: mp.e - 1))  # K1
    add(P("inv_1px4", 0, 1, lambda x, p: 1 / (1 + x**4)))  # K8
    # K9: 2/(2 + sin 10 pi x), five periods.
    add(P("sin_rational", 0, 1, lambda x, p: 2 / (2 + mp.sin(p[0] * x)), p=[R(10 * PI)], grid=40))
    add(P("k5_poles", -1, 1, lambda x, p: 1 / (x**4 + x**2 + p[0]), p=[R("0.9")], grid=32))  # K5
    # K20: poles at +-1.0025i.
    add(P("k20_poles", -1, 1, lambda x, p: 1 / (x**2 + p[0]), p=[R("1.005")],
          exact=lambda p: 2 * mp.atan(1 / mp.sqrt(p[0])) / mp.sqrt(p[0]), grid=32))
    add(P("inv_1px", 0, 1, lambda x, p: 1 / (1 + x), exact=lambda p: mp.log(2)))  # K10
    add(P("inv_1pexp", 0, 1, lambda x, p: 1 / (1 + mp.exp(x)), exact=lambda p: 1 - mp.log((1 + mp.e) / 2)))  # K11
    # K12: x/(e^x - 1), 0/0 at 0 (removable; the rules never sample an end).
    add(P("x_expm1", 0, 1, lambda x, p: x / mp.expm1(x) if x != 0 else mp.mpf(1)))
    add(P("ba1_t_log1p", 0, 1, lambda x, p: x * mp.log1p(x), exact=lambda p: mp.mpf(1) / 4))
    add(P("ba2_t2_atan", 0, 1, lambda x, p: x**2 * mp.atan(x), exact=lambda p: (PI - 2 + 2 * mp.log(2)) / 12))
    hp = R(PI / 2)
    add(P("ba3_exp_cos", 0, hp, lambda x, p: mp.exp(x) * mp.cos(x),
          exact=lambda p: (mp.exp(hp) * (mp.cos(hp) + mp.sin(hp)) - 1) / 2, pts=[PI / 2] if hp > PI / 2 else []))
    add(P("ba4_ahmed", 0, 1, lambda x, p: mp.atan(mp.sqrt(2 + x**2)) / ((1 + x**2) * mp.sqrt(2 + x**2)),
          exact=lambda p: 5 * PI**2 / 96))
    add(P("runge", -1, 1, lambda x, p: 1 / (1 + 25 * x**2), exact=lambda p: 2 * mp.atan(5) / 5, grid=32))
    add(P("exp_cos_periodic", 0, R(2 * PI), lambda x, p: mp.exp(mp.cos(x)), grid=32))
    # Boost's analytic stress test: x sin(2 e^{2 sin(2 e^{2x})}), many oscillations near 1.
    add(P("boost_wild", -1, 1, lambda x, p: x * mp.sin(2 * mp.exp(2 * mp.sin(2 * mp.exp(2 * x)))), grid=400,
          promise="auto"))
    # K4: the Clenshaw-Curtis early-termination trap; its x^4 coefficient nearly vanishes.
    add(P("k4_early_term", -1, 1, lambda x, p: p[0] * mp.cosh(x) - mp.cos(x), p=[R("0.92")],
          exact=lambda p: 2 * p[0] * mp.sinh(1) - 2 * mp.sin(1)))
    p = [R("1.1"), R("1.2"), R("1.3")]
    # Burkardt p34: cancellation between the factors.
    add(P("cancel_poly", 0, 1, lambda x, p: (10 * x - 1) * (10 * x - p[0]) * (10 * x - p[1]) * (10 * x - p[2]),
          p=p, pts=[mp.mpf(1) / 10, p[0] / 10, p[1] / 10, p[2] / 10]))
    # mpmath xfail: log(1 + x^2)/x^2, removable at 0.
    add(P("log1p_x2", 0, 1, lambda x, p: mp.log1p(x * x) / (x * x) if x != 0 else mp.mpf(1),
          exact=lambda p: PI / 2 - mp.log(2)))
    add(P("gauss_bump", 0, 1, lambda x, p: mp.exp(-9 * (x - mp.mpf(3) / 4) ** 2),
          exact=lambda p: mp.sqrt(PI) / 6 * (mp.erf(mp.mpf(3) / 4) + mp.erf(mp.mpf(9) / 4))))
    # Boost: atan x/(x(x^2 + 1)), removable at 0.
    add(P("atan_rational", 0, 1, lambda x, p: mp.atan(x) / (x * (x * x + 1)) if x != 0 else mp.mpf(1),
          exact=lambda p: PI * mp.log(2) / 8 + mp.catalan / 2))
    return cs


if __name__ == "__main__":
    write("smooth", cases)
