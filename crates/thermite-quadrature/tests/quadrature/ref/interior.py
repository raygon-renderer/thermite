"""Interior kinks, jumps and singularities: subdivision (Auto across lanes) or planner hints."""

from common import PI, P, mp, rnd, write


def cases(ty, rng):
    R = lambda x: rnd(x, ty)
    one = mp.mpf(1)
    cs = []
    add = cs.append
    c = R("0.3")
    add(P("k2_step", 0, 1, lambda x, p: one if x >= p[0] else mp.mpf(0), p=[c], exact=lambda p: 1 - p[0], pts=[c],
          hints=[(c, False)]))
    # K24: floor(e^x), 19 jumps (Waldvogel), more than the planner's breakpoints. The test's jumps
    # sit where the rounded exp crosses an integer, within an ulp of ln k: a sliver of height 1,
    # below the rounding level.
    add(P("k24_floor_exp", 0, 3, lambda x, p: mp.floor(mp.exp(x)), exact=lambda p: 60 - mp.log(mp.factorial(20)),
          pts=[mp.log(k) for k in range(2, 21)]))
    # K25: kink at 1, jump at 3.
    add(P("k25_piecewise", 0, 5, lambda x, p: (x + 1) if x < 1 else ((3 - x) if x <= 3 else mp.mpf(2)),
          exact=lambda p: mp.mpf(15) / 2, pts=[1, 3], hints=[(one, False), (3 * one, False)]))
    add(P("min_abs_1", -2, 2, lambda x, p: min(abs(x), one), exact=lambda p: mp.mpf(3), pts=[-1, 0, 1],
          hints=[(-one, False), (0 * one, False), (one, False)]))
    add(P("sign", -0.5, 1, lambda x, p: one if x >= 0 else -one, exact=lambda p: one / 2, pts=[0],
          hints=[(0 * one, False)]))
    # Burkardt p6: sqrt|x + 1/2|, infinite slope at -1/2.
    add(P("sqrt_abs_half", -1, 1, lambda x, p: mp.sqrt(abs(x + one / 2)),
          exact=lambda p: (mp.sqrt(2) + 3 * mp.sqrt(6)) / 6, pts=[-one / 2], hints=[(-one / 2, True)]))
    # |x - c|^a (Burkardt p39/p40, Lyness-Kaganove 23), offset form from the singular point.
    for name, cv, alphas in [("abs_pow_third", one / 3, ["-0.5", "-0.8", "-0.9", "0.5", "1.5", "2.1"]),
                             ("abs_pow_pi4", PI / 4, ["-0.5", "-0.9"])]:
        for a in alphas:
            p = [R(a), R(cv)]
            # At a = -0.9 in f32 the area within the smallest normal (1.2e-38) of c,
            # 2 d^0.1/0.1 = 3.2e-3, is 1.7e-4 of the total: half the tolerance (3.5e-4), which no
            # estimate can certify; no promise there.
            promise = "none" if (ty == "f32" and a == "-0.9") else "adaptive"
            add(P(name, 0, 1, lambda x, p: abs(x - p[1]) ** p[0], p=p,
                  exact=lambda p: ((1 - p[1]) ** (p[0] + 1) + p[1] ** (p[0] + 1)) / (p[0] + 1), pts=[p[1]],
                  hints=[(p[1], float(a) < 1)], near={p[1]: lambda t, p: abs(t) ** p[0]}, promise=promise))
    c = R("0.7")
    add(P("log_abs", 0, 1, lambda x, p: mp.log(abs(x - p[0])), p=[c],
          exact=lambda p: (1 - p[0]) * (mp.log(1 - p[0]) - 1) + p[0] * (mp.log(p[0]) - 1), pts=[c],
          hints=[(c, True)], near={c: lambda t, p: mp.log(abs(t))}))
    # Burkardt p35.
    add(P("rsqrt_abs_wide", -9, 100, lambda x, p: 1 / mp.sqrt(abs(x)), exact=lambda p: mp.mpf(26), pts=[0],
          hints=[(0 * one, True)]))
    # GSL f454 / QUADPACK p.104 (QAGP): log singularities at 1 and sqrt 2.
    s2 = mp.sqrt(2)
    add(P("qagp", 0, 3, lambda x, p: x**3 * mp.log(abs((x * x - 1) * (x * x - 2))), pts=[1, s2],
          hints=[(one, True), (R(s2), True)],
          near={one: lambda t, p: (1 + t) ** 3 * mp.log(abs(t * (2 + t) * ((1 + t) ** 2 - 2))),
                s2: lambda t, p: (s2 + t) ** 3 * mp.log(abs((1 + t * (2 * s2 + t)) * t * (2 * s2 + t)))}))
    # Burkardt p53: 1/sqrt|x^2 + 2x - 2|, root at sqrt 3 - 1 (x^2 + 2x - 2 = t (t + 2 sqrt 3)).
    rho = mp.sqrt(3) - 1
    add(P("rsqrt_quadratic", 0, 1, lambda x, p: 1 / mp.sqrt(abs(x * x + 2 * x - 2)), pts=[rho],
          hints=[(R(rho), True)], near={rho: lambda t, p: 1 / mp.sqrt(abs(t * (t + 2 * mp.sqrt(3))))}))
    c = R(mp.e - 2)
    # Burkardt p29: 1/(x + 2) below e - 2, else 0.
    add(P("trunc_recip", 0, 1, lambda x, p: 1 / (x + 2) if x < p[0] else mp.mpf(0), p=[c],
          exact=lambda p: mp.log((p[0] + 2) / 2), pts=[c], hints=[(c, False)]))
    for c in cs:
        if c.promise == "all":
            c.promise = "adaptive"
    return cs


if __name__ == "__main__":
    write("interior", cases)
