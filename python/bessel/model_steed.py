"""Steed's method, collapsed to `n = 0`, modelled before porting.

This is the candidate arm 3 - the bridge across the measured `(6, 16)` gap where neither the
ascending series nor the Hankel expansion reaches full precision.

Boost's `bessel_jy` runs Steed at a reduced order `u = v - round(v)` with `|u| <= 1/2` and
then recurs `n = round(v)` steps to reach `v`. That machinery exists to reach HIGH orders. For
a gap arm we can evaluate at `v` directly, and setting `n = 0` collapses the whole thing:

    prev    = fv * s * init          ->  ratio = 1
    current = s * init               ->  fu = fv,  sign(current) = s

leaving

    fv, s   = CF1(v, x)              # J_{v+1}/J_v, and the sign of the denominator chain
    p, q    = CF2(v, x)
    t       = v/x - fv               # = J'_v / J_v
    gamma   = (p - t) / q
    J_v     = s * sqrt(W / (q + gamma (p - t))),      W = 2/(pi x)
    Y_v     = gamma * J_v

Six lines. What this script checks is that those six lines are right, and specifically that
the two places a sign can be lost - `s` from CF1, and the `sqrt` that only ever returns a
magnitude - are handled.

Two things it also establishes, both of which change the port:

  1. **CF1 needs a sign that a magnitude-only Lentz cannot give.** Boost flips `s` whenever
     `D < 0`. Core's `lentz` does not track that.
  2. **CF2 is a COMPLEX continued fraction.** Core's `lentz` is real, so it cannot express
     CF2 at all - this is the third time the same two-accumulator limitation has come up,
     after `sin_cos` and the Hankel P/Q split.

So the port needs both written locally, not just an assembly over the shipped driver.
"""

from __future__ import annotations

import math

from mpmath import besselj, bessely, mp, mpf

mp.dps = 60

TINY = math.sqrt(2.2250738585072014e-308)
EPS = 2.220446049250313e-16
TOL = 2 * EPS
MAXIT = 10_000


def cf1(v: float, x: float):
    """`J_{v+1}/J_v` by modified Lentz, plus the denominator sign chain.

    `b0 = 0`, `a_j = -1`, `b_j = 2(v+j)/x`. Boost's `CF1_jy`, `bessel_jy.hpp:143`.
    """
    c = f = TINY
    d = 0.0
    s = 1
    for k in range(1, MAXIT):
        a = -1.0
        b = 2.0 * (v + k) / x
        c = b + a / c
        d = b + a * d
        if c == 0.0:
            c = TINY
        if d == 0.0:
            d = TINY
        d = 1.0 / d
        delta = c * d
        f *= delta
        # The sign a magnitude-only Lentz throws away.
        if d < 0.0:
            s = -s
        if abs(delta - 1.0) < TOL:
            return -f, s, k
    return -f, s, MAXIT


def cf2(v: float, x: float):
    """`(p, q)` by a COMPLEX modified Lentz. Boost's `CF2_jy`, `bessel_jy.hpp:249`.

    Carried as separate real and imaginary parts because complex arithmetic measured ~10x
    slower in Boost's own testing.
    """
    v2 = v * v
    cr = fr = -0.5 / x
    ci = fi = 1.0

    # The first step is special: `a` is complex exactly once.
    a = (0.25 - v2) / x
    br = 2.0 * x
    bi = 2.0
    temp = cr * cr + 1.0
    ci = bi + a * cr / temp
    cr = br + a / temp
    dr, di = br, bi
    if abs(cr) + abs(ci) < TINY:
        cr = TINY
    if abs(dr) + abs(di) < TINY:
        dr = TINY
    temp = dr * dr + di * di
    dr, di = dr / temp, -di / temp
    delta_r = cr * dr - ci * di
    delta_i = ci * dr + cr * di
    fr, fi = fr * delta_r - fi * delta_i, fr * delta_i + fi * delta_r

    for k in range(2, MAXIT):
        a = (k - 0.5) ** 2 - v2
        bi += 2.0
        temp = cr * cr + ci * ci
        cr = br + a * cr / temp
        ci = bi - a * ci / temp
        dr = br + a * dr
        di = bi + a * di
        if abs(cr) + abs(ci) < TINY:
            cr = TINY
        if abs(dr) + abs(di) < TINY:
            dr = TINY
        temp = dr * dr + di * di
        dr, di = dr / temp, -di / temp
        delta_r = cr * dr - ci * di
        delta_i = ci * dr + cr * di
        fr, fi = fr * delta_r - fi * delta_i, fr * delta_i + fi * delta_r
        if abs(delta_r - 1.0) + abs(delta_i) < TOL:
            return fr, fi, k
    return fr, fi, MAXIT


def steed(v: float, x: float):
    """`(J_v, Y_v)` and the two iteration counts."""
    fv, s, k1 = cf1(v, x)
    p, q, k2 = cf2(v, x)

    t = v / x - fv                      # J'_v / J_v
    gamma = (p - t) / q
    if gamma == 0.0:
        gamma = v * EPS / x             # Boost's guard: never let gamma cancel to zero

    w = 2.0 / (math.pi * x)             # the Wronskian
    jv = s * math.sqrt(w / (q + gamma * (p - t)))
    yv = gamma * jv

    return jv, yv, k1, k2


def env(x: float, true_val) -> float:
    return float(max(mp.sqrt(mpf(2) / (mp.pi * mpf(x))), abs(true_val)))


def main() -> None:
    print("Steed at n = 0, envelope-relative error in eps, across and beyond the gap")
    print(f"  {'nu':>8}  {'x':>6}  {'J err':>9}  {'Y err':>9}  {'CF1':>5}  {'CF2':>5}")

    worst_j = worst_y = 0.0
    max_k1 = max_k2 = 0

    for nu in [0.0, 1.0 / 3.0, 0.5, 2.0 / 3.0, 1.0, 2.0, -1.0 / 3.0]:
        for x in [4, 6, 8, 10, 12, 14, 16, 20, 30]:
            jv, yv, k1, k2 = steed(nu, x)

            jt = besselj(mpf(nu), mpf(x))
            yt = bessely(mpf(nu), mpf(x))

            ej = abs(jv - float(jt)) / (env(x, jt) * EPS)
            ey = abs(yv - float(yt)) / (env(x, yt) * EPS)

            worst_j, worst_y = max(worst_j, ej), max(worst_y, ey)
            max_k1, max_k2 = max(max_k1, k1), max(max_k2, k2)

            print(f"  {nu:8.4f}  {x:>6}  {ej:9.2f}  {ey:9.2f}  {k1:>5}  {k2:>5}")

    print()
    print(f"  worst J {worst_j:.2f} eps, worst Y {worst_y:.2f} eps")
    print(f"  iterations: CF1 up to {max_k1}, CF2 up to {max_k2}")


main()
