"""Genz 1984's test families in one dimension, random draws (parameter ranges ours)."""

from common import DRAWS, P, mp, rnd, write


def cases(ty, rng):
    R = lambda x: rnd(x, ty)
    U = lambda lo, hi: mp.mpf(rng.uniform(lo, hi))
    cs = []
    add = cs.append
    for _ in range(DRAWS):
        u, a = R(U(0, 1)), R(U(5, 50))
        add(P("genz_oscillatory", 0, 1, lambda x, p: mp.cos(p[0] + p[1] * x), p=[R(2 * mp.pi * u), a],
              exact=lambda p: (mp.sin(p[0] + p[1]) - mp.sin(p[0])) / p[1], grid=32, promise="auto"))
        u, a = R(U(0, 1)), R(U(5, 50) ** -2)
        add(P("genz_product_peak", 0, 1, lambda x, p: 1 / (p[0] + (x - p[1]) ** 2), p=[a, u],
              exact=lambda p: (mp.atan((1 - p[1]) / mp.sqrt(p[0])) + mp.atan(p[1] / mp.sqrt(p[0]))) / mp.sqrt(p[0]),
              pts=[u], grid=32, hints=[(u, False)], promise="adaptive"))
        a = R(U(1, 20))
        add(P("genz_corner_peak", 0, 1, lambda x, p: 1 / (1 + p[0] * x) ** 2, p=[a], exact=lambda p: 1 / (1 + p[0]),
              promise="auto"))
        u, a = R(U(0, 1)), R(U(5, 50))
        add(P("genz_gaussian", 0, 1, lambda x, p: mp.exp(-(p[0] * (x - p[1])) ** 2), p=[a, u],
              exact=lambda p: mp.sqrt(mp.pi) / (2 * p[0]) * (mp.erf(p[0] * (1 - p[1])) + mp.erf(p[0] * p[1])), pts=[u],
              grid=32, hints=[(u, False)], promise="adaptive"))
        u, a = R(U(0, 1)), R(U(5, 50))
        add(P("genz_continuous", 0, 1, lambda x, p: mp.exp(-p[0] * abs(x - p[1])), p=[a, u],
              exact=lambda p: (2 - mp.exp(-p[0] * p[1]) - mp.exp(-p[0] * (1 - p[1]))) / p[0], pts=[u],
              hints=[(u, False)], promise="adaptive"))
        u, a = R(U(0, 1)), R(U(1, 10))
        add(P("genz_discontinuous", 0, 1, lambda x, p: mp.exp(p[0] * x) if x <= p[1] else mp.mpf(0), p=[a, u],
              exact=lambda p: (mp.exp(p[0] * p[1]) - 1) / p[0], pts=[u], hints=[(u, False)], promise="adaptive"))
    return cs


if __name__ == "__main__":
    write("genz", cases, header=f"{DRAWS} draws per family.", seed=3)
