"""The Lyness-Kaganove families as Gonnet 2010 (eqs 23-28) uses them, random draws."""

from common import DRAWS, P, mp, rnd, write


def abs_cos_area(u):
    """The integral of |cos| over [0, u]."""
    n = mp.floor(u / mp.pi)
    r = u - n * mp.pi
    return 2 * n + (mp.sin(r) if r <= mp.pi / 2 else 2 - mp.sin(r))


def peak_area(w, l):
    """The integral of w/((x - l)^2 + w) over [1, 2]."""
    s = mp.sqrt(w)
    return s * (mp.atan((2 - l) / s) + mp.atan((l - 1) / s))


def cases(ty, rng):
    R = lambda x: rnd(x, ty)
    U = lambda lo, hi: mp.mpf(rng.uniform(lo, hi))
    cs = []
    add = cs.append
    for _ in range(DRAWS):
        # 23: |x - l|^a, a in [-0.5, 0].
        lam, a = R(U(0, 1)), R(U(-0.5, 0))
        add(P("lk23_abs_pow", 0, 1, lambda x, p: abs(x - p[1]) ** p[0], p=[a, lam],
              exact=lambda p: (p[1] ** (p[0] + 1) + (1 - p[1]) ** (p[0] + 1)) / (p[0] + 1), pts=[lam],
              hints=[(lam, True)], near={lam: lambda t, p: abs(t) ** p[0]}))
        # 24: a jump to e^{ax} at l, a in (0, 1].
        lam, a = R(U(0, 1)), R(U(0.001, 1))
        add(P("lk24_jump_exp", 0, 1, lambda x, p: mp.exp(p[0] * x) if x > p[1] else mp.mpf(0), p=[a, lam],
              exact=lambda p: (mp.exp(p[0]) - mp.exp(p[0] * p[1])) / p[0], pts=[lam], hints=[(lam, False)]))
        # 25: a cusp e^{-a|x - l|}, a in (0, 4].
        lam, a = R(U(0, 1)), R(U(0.001, 4))
        add(P("lk25_cusp", 0, 1, lambda x, p: mp.exp(-p[0] * abs(x - p[1])), p=[a, lam],
              exact=lambda p: (2 - mp.exp(-p[0] * p[1]) - mp.exp(-p[0] * (1 - p[1]))) / p[0], pts=[lam],
              hints=[(lam, False)]))
        # 26: a peak 10^(a/2) wide on [1, 2], a in [-6, -3].
        lam, w = R(U(1, 2)), R(mp.mpf(10) ** U(-6, -3))
        add(P("lk26_peak", 1, 2, lambda x, p: p[0] / ((x - p[1]) ** 2 + p[0]), p=[w, lam],
              exact=lambda p: peak_area(p[0], p[1]), pts=[lam], grid=64, hints=[(lam, False)]))
        # 27: four such peaks sharing one width, a in [-5, -3] (the PDF's upper index is garbled;
        # 4 per ar5iv).
        lams = [R(U(1, 2)) for _ in range(4)]
        w = R(mp.mpf(10) ** U(-5, -3))
        add(P("lk27_peaks", 1, 2, lambda x, p: sum(p[0] / ((x - l) ** 2 + p[0]) for l in p[1:5]), p=[w] + lams,
              exact=lambda p: sum(peak_area(p[0], l) for l in p[1:5]), pts=lams, grid=64,
              hints=[(l, False) for l in sorted(set(lams))]))
        # 28: a chirp whose integral is far below its L1 norm; the tolerance is relative to L1.
        lam = R(U(0, 1))
        beta = R(mp.mpf(10) ** U(1.8, 2) / max(lam**2, (1 - lam) ** 2))
        add(P("lk28_chirp", 0, 1, lambda x, p: 2 * p[0] * (x - p[1]) * mp.cos(p[0] * (x - p[1]) ** 2), p=[beta, lam],
              exact=lambda p: mp.sin(p[0] * (1 - p[1]) ** 2) - mp.sin(p[0] * p[1] ** 2), pts=[lam], grid=200,
              hints=[(lam, False)], l1=abs_cos_area(beta * lam**2) + abs_cos_area(beta * (1 - lam) ** 2)))
    for c in cs:
        c.promise = "adaptive"
        # 23-27 are nonnegative: L1 is the integral (checked against quadrature on the first
        # draws); 28 carries its own.
        if c.l1 is None:
            c.l1 = c.exact(c.p)
    return cs


if __name__ == "__main__":
    write("lyness", cases, header=f"{DRAWS} draws per family.", seed=2, checked=1)
