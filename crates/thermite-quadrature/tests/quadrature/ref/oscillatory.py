"""Oscillatory integrands."""

from common import PI, P, mp, rnd, write


def cases(ty, rng):
    R = lambda x: rnd(x, ty)
    tp, pr = R(2 * PI), R(PI)
    cs = []
    add = cs.append
    # K13: sin(100 pi x)/(pi x), 0/0 at 0.
    add(P("k13_sinc", 0, 1, lambda x, p: mp.sin(p[0] * x) / (p[1] * x) if x != 0 else p[0] / p[1],
          p=[R(100 * PI), R(PI)], exact=lambda p: mp.si(p[0]) / p[1], grid=200, promise="adaptive"))
    # K17: 50 (sin(50 pi x)/(50 pi x))^2.
    add(P("k17_sinc_sq", 0, 1, lambda x, p: 50 * (mp.sin(p[0] * x) / (p[0] * x)) ** 2 if x != 0 else mp.mpf(50),
          p=[R(50 * PI)], grid=200, promise="adaptive"))
    # K22: 4 pi^2 x sin(20 pi x) cos(2 pi x).
    add(P("k22_osc", 0, 1, lambda x, p: p[0] * x * mp.sin(p[1] * x) * mp.cos(p[2] * x),
          p=[R(4 * PI**2), R(20 * PI), R(2 * PI)], grid=100, promise="adaptive"))
    # K18: cos(cos x + 3 sin x + 2 cos 2x + 3 sin 2x + 3 cos 3x) on [0, pi].
    add(P("k18_phase", 0, pr,
          lambda x, p: mp.cos(mp.cos(x) + 3 * mp.sin(x) + 2 * mp.cos(2 * x) + 3 * mp.sin(2 * x) + 3 * mp.cos(3 * x)),
          grid=100, promise="auto"))
    # QuadGK.jl: sin(33x + 5 cos 20x).
    add(P("chirp_33", 0, 1, lambda x, p: mp.sin(33 * x + 5 * mp.cos(20 * x)), grid=200, promise="adaptive"))
    add(P("cos_200", 0, 1, lambda x, p: mp.cos(200 * x), exact=lambda p: mp.sin(200) / 200, grid=200,
          promise="adaptive"))
    # Burkardt p23: sin(1/x)/x, infinitely many oscillations at 0. With u = 1/x it is
    # int_1^inf sin(u)/u du = pi/2 - Si(1), and its L1 norm int_1^inf |sin u|/u du diverges: a
    # tolerance relative to L1 means nothing, and no rule can resolve it; honesty only (not
    # quadrature-checked: mp.quad cannot either).
    add(P("sin_recip", 0, 1, lambda x, p: mp.sin(1 / x) / x if x != 0 else mp.mpf(0),
          exact=lambda p: PI / 2 - mp.si(1), promise="none", unchecked=True))
    # Burkardt p28: e^-x sin 50x on [0, 2 pi].
    add(P("exp_sin50", 0, tp, lambda x, p: mp.exp(-x) * mp.sin(50 * x),
          exact=lambda p: 50 * (1 - mp.exp(-tp) * (mp.cos(50 * tp) + mp.sin(50 * tp) / 50)) / 2501, grid=200,
          promise="adaptive"))
    # GSL f456 / QUADPACK p.110: ln x sin(10 pi x).
    add(P("log_sin", 0, 1, lambda x, p: mp.log(x) * mp.sin(p[0] * x), p=[R(10 * PI)], grid=100, sa=True,
          promise="adaptive"))
    # Burkardt p38: cos(8 sin x) on [0, pi].
    add(P("cos_8sin", 0, pr, lambda x, p: mp.cos(8 * mp.sin(x)), grid=64, promise="auto"))
    # Burkardt p30.
    add(P("multi_cos", 2, 7,
          lambda x, p: mp.cos(x) + 5 * mp.cos(p[0] * x) - 2 * mp.cos(2 * x) + 5 * mp.cos(p[1] * x) + 7 * mp.cos(9 * x),
          p=[R("1.6"), R("4.5")], grid=100, promise="auto"))
    return cs


if __name__ == "__main__":
    write("oscillatory", cases)
