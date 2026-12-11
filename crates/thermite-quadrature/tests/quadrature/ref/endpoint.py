"""Endpoint singularities: tanh-sinh's territory. Every case marks both ends singular for the
planner (a regular end so marked only starts on tanh-sinh); the test's offset forms take the
distance to a singular end from the exact offset."""

from common import PI, P, below, mp, rnd, write


def cases(ty, rng):
    R = lambda x: rnd(x, ty)
    hp = below(PI / 2, ty)  # pi/2 from below: tan, ln cos stay finite on [0, hp]
    D = PI / 2 - hp  # exact, for the references' offset forms
    dlt = R(D)  # the test's complement: pi/2 - x = dlt + (hp - x)
    one = mp.mpf(1)
    cs = []
    add = cs.append
    add(P("sqrt", 0, 1, lambda x, p: mp.sqrt(x), exact=lambda p: mp.mpf(2) / 3))  # K3
    add(P("x_sqrt_x", 0, 1, lambda x, p: x * mp.sqrt(x), exact=lambda p: mp.mpf(2) / 5))  # K6
    add(P("rsqrt", 0, 1, lambda x, p: 1 / mp.sqrt(x), exact=lambda p: mp.mpf(2)))  # K7
    add(P("log", 0, 1, lambda x, p: mp.log(x), exact=lambda p: mp.mpf(-1)))  # K19
    add(P("log_sq", 0, 1, lambda x, p: mp.log(x) ** 2, exact=lambda p: mp.mpf(2)))  # Ba8
    add(P("sqrt_log", 0, 1, lambda x, p: mp.sqrt(x) * mp.log(x), exact=lambda p: -mp.mpf(4) / 9))  # Ba5
    add(P("log_rsqrt", 0, 1, lambda x, p: mp.log(x) / mp.sqrt(x), exact=lambda p: mp.mpf(-4)))  # Burkardt p48
    # Boost: ln x ln(1 - x), offset form.
    add(P("log_log1m", 0, 1, lambda x, p: mp.log(x) * mp.log(1 - x), exact=lambda p: 2 - PI**2 / 6,
          near={one: lambda t, p: mp.log1p(t) * mp.log(-t)}))
    # x^a ln(1/x) (QUADPACK p.83). The area below the smallest normal, 1e-308 (f64) or 1e-38
    # (f32), is d^{a+1} (1 - (a+1) ln d)/(a+1)^2 at d: for a = -0.9 that is 0.12 of the total 100
    # in f64 and 0.26 in f32, so no rule can converge there.
    for a in ["-0.9", "-0.5", "0.5", "2.6"]:
        add(P("xa_log", 0, 1, lambda x, p: -x ** p[0] * mp.log(x), p=[R(a)], exact=lambda p: 1 / (p[0] + 1) ** 2,
              promise="none" if a == "-0.9" else "ts"))
    add(P("sqrt_log_inv", 0, 1, lambda x, p: mp.sqrt(-mp.log(x)), exact=lambda p: mp.sqrt(PI) / 2))  # Burkardt p33
    # GSL f458 / QUADPACK p.108: a log singularity so weak it reads as smooth.
    add(P("weak_log", 0, 1, lambda x, p: mp.log(x) / (1 + mp.log(x) ** 2) ** 2))
    # Burkardt p43: (ln 1/x)^(a-1), a = 0.3 (the exponent a - 1 rounded): singular at 1 (offset
    # form), log-flat at 0.
    add(P("log_pow", 0, 1, lambda x, p: (-mp.log(x)) ** p[0], p=[R("-0.7")], exact=lambda p: mp.gamma(p[0] + 1),
          near={one: lambda t, p: (-mp.log1p(t)) ** p[0]}))
    # Burkardt p42: sin(x)^(a-1) on [0, pi/2], a = 0.3.
    add(P("sin_pow", 0, hp, lambda x, p: mp.sin(x) ** p[0], p=[R("-0.7")]))
    add(P("ba6_sqrt_1mt2", 0, 1, lambda x, p: mp.sqrt(1 - x * x), exact=lambda p: PI / 4,
          near={one: lambda t, p: mp.sqrt(-t * (2 + t))}))
    add(P("ba7_sqrt_t_1mt2", 0, 1, lambda x, p: mp.sqrt(x) / mp.sqrt(1 - x * x),
          exact=lambda p: 2 * mp.sqrt(PI) * mp.gamma(mp.mpf(3) / 4) / mp.gamma(mp.mpf(1) / 4),
          near={one: lambda t, p: mp.sqrt(1 + t) / mp.sqrt(-t * (2 + t))}))
    # ln cos t on [0, pi/2]: offset form, cos x = sin(dlt + (hp - x)).
    add(P("ba9_log_cos", 0, hp, lambda x, p: mp.log(mp.cos(x)), p=[dlt],
          near={hp: lambda t, p: mp.log(mp.sin(D - t))}))
    # sqrt(tan t) on [0, pi/2]: offset form, tan x = 1/tan(dlt + (hp - x)).
    add(P("ba10_sqrt_tan", 0, hp, lambda x, p: mp.sqrt(mp.tan(x)), p=[dlt],
          near={hp: lambda t, p: 1 / mp.sqrt(mp.tan(D - t))}))
    # The same evaluated naively, tan of the rounded node: the singularity is dlt past hp, and
    # the area within one ulp of hp, 2 sqrt(ulp) = 3e-8 (f64) of 2.2, is above the tolerance.
    add(P("ba10_sqrt_tan_plain", 0, hp, lambda x, p: mp.sqrt(mp.tan(x)), p=[dlt], promise="none",
          near={hp: lambda t, p: 1 / mp.sqrt(mp.tan(D - t))}))
    # tan(x)^h on [0, pi/2] (Boost, complement functor): offset form.
    for h in ["0.01", "0.5", "0.95"]:
        add(P("tan_pow", 0, hp, lambda x, p: mp.tan(x) ** p[1], p=[dlt, R(h)],
              near={hp: lambda t, p: mp.tan(D - t) ** -p[1]}))
    # (x/(1 - x))^p (Boost): offset form. At |p| = 0.99 the area within the smallest normal of
    # the singular end is d^{0.01}/0.01 = 0.08 (f64) of 31.8: no rule can converge.
    for q in ["-0.99", "-0.5", "0.5", "0.99"]:
        add(P("x_1mx_pow", 0, 1, lambda x, p: (x / (1 - x)) ** p[0], p=[R(q)],
              exact=lambda p: PI * p[0] / mp.sin(PI * p[0]), promise="none" if q in ["-0.99", "0.99"] else "ts",
              near={one: lambda t, p: ((1 + t) / -t) ** p[0]}))
    # Burkardt p45: cos(4x)/sqrt(x(1 - x)): offset form.
    add(P("cos_rsqrt_x1mx", 0, 1, lambda x, p: mp.cos(4 * x) / mp.sqrt(x * (1 - x)),
          exact=lambda p: PI * mp.cos(2) * mp.besselj(0, 2),
          near={one: lambda t, p: mp.cos(4 * (1 + t)) / mp.sqrt(-(1 + t) * t)}))
    # Burkardt p27.
    add(P("rsqrt_plus_cbrt", 0, 1, lambda x, p: 1 / (mp.sqrt(x) + mp.cbrt(x)), exact=lambda p: 5 - 6 * mp.log(2)))
    # Burkardt p41: 1/(sqrt(1 - x^2)(x + 1 + 2^-a)): both ends singular, a near-pole at -1.
    for a in [3, 10, 20]:
        add(P("alg_near_pole", -1, 1, lambda x, p: 1 / (mp.sqrt(1 - x * x) * (x + 1 + p[0])), p=[mp.mpf(2) ** -a],
              exact=lambda p: PI / mp.sqrt((1 + p[0]) ** 2 - 1),
              near={-one: lambda t, p: 1 / (mp.sqrt(t * (2 - t)) * (t + p[0])),
                    one: lambda t, p: 1 / (mp.sqrt(-t * (2 + t)) * (2 + t + p[0]))}))
    # mpmath xfails, offset forms.
    add(P("atan_x_sqrt", 0, 1, lambda x, p: mp.atan(x) / (x * mp.sqrt(1 - x * x)) if x != 0 else mp.mpf(1),
          exact=lambda p: PI * mp.log(1 + mp.sqrt(2)) / 2,
          near={one: lambda t, p: mp.atan(1 + t) / ((1 + t) * mp.sqrt(-t * (2 + t)))}))
    add(P("x2_quartic", 0, 1, lambda x, p: x**2 / ((1 + x**4) * mp.sqrt(1 - x**4)), exact=lambda p: PI / 8,
          near={one: lambda t, p: (1 + t) ** 2 / ((1 + (1 + t) ** 4) * mp.sqrt(-t * (2 + t) * (2 + 2 * t + t * t)))}))
    # Boost: t^2 ln t/((t^2 - 1)(t^4 + 1)), 0/0 at 1 (offset form).
    add(P("log_rational", 0, 1,
          lambda x, p: x**2 * mp.log(x) / ((x * x - 1) * (x**4 + 1)) if x != 1 else mp.mpf(1) / 4,
          exact=lambda p: PI**2 * (2 - mp.sqrt(2)) / 32))
    for c in cs:
        c.sa = c.sb = True
        if c.promise == "all":
            c.promise = "ts"
    return cs


if __name__ == "__main__":
    write("endpoint", cases)
