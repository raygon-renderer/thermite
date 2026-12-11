"""Temme's series for `Y_v`, `Y_{v+1}` at small `x`, modelled before porting.

The fourth and last arm. Steed covers `x > 2` comfortably and stays accurate down to about
`x = 0.5`, but its CF2 iteration count grows like `1/x` - 22 at `x = 4`, 150 at `0.5`, 5392 at
`0.01` - and below `0.5` it fails outright. Temme is what Boost uses for `x <= 2`.

Boost's `temme_jy` (`bessel_jy.hpp:75`), which this reproduces:

    gp, gm = tgamma1pm1(+-v)
    sigma  = -v log(x/2)
    d      = sinh(sigma)/sigma
    e      = 2 sin_pi(v/2)^2 / v
    g1     = (gp - gm) / ((1+gp)(1+gm) 2v)
    g2     = (2 + gp + gm) / ((1+gp)(1+gm) 2)
    vspv   = v / sin_pi(v)
    f      = (g1 cosh(sigma) - g2 log(x/2) d) 2 vspv
    p      = vspv / ((x/2)^v (1+gm))
    q      = vspv (x/2)^v / (1+gp)

then a two-accumulator recurrence in `k`, and `Y_v = -sum`, `Y_{v+1} = -2 sum1 / x`.

What is being checked here, beyond the algebra:

  1. **The four 0/0 guards.** `d`, `e`, `g1` and `vspv` are all `0/0` at `v = 0` and all four
     have a finite limit. In a SIMD port each becomes a `select`, so each is a place to be
     wrong in a way that only shows up at one input.
  2. **Whether the guards need to be wide or narrow.** Boost tests `< eps`; if the direct
     expression is well behaved for small nonzero `v` then `== 0` is enough, and a narrow
     guard is one less way to be subtly wrong.
  3. **`|v| <= 1/2` is a precondition**, asserted in Boost. Confirm it really does fall apart
     outside, so the port's order reduction is justified rather than copied.
"""

from __future__ import annotations

import math

from mpmath import bessely, mp, mpf

mp.dps = 60

EPS = 2.220446049250313e-16
TOL = EPS
MAXIT = 5000
EULER = 0.5772156649015329


def tgamma1pm1_pair(v: float):
    """`(Gamma(1+v)-1, Gamma(1-v)-1)` the way the shipped kernel does it: the zeta series for
    `lnGamma`, split by parity, then `expm1`."""
    from mpmath import loggamma

    # The port evaluates a 50-term series; at model precision the closed form is equivalent and
    # what is being checked here is Temme, not the gamma helper (which has its own tests).
    return float(mp.expm1(loggamma(1 + mpf(v)))), float(mp.expm1(loggamma(1 - mpf(v))))


def temme_y(v: float, x: float, narrow_guards: bool = False):
    """`(Y_v, Y_{v+1})`. `narrow_guards` uses `== 0` instead of `< eps` for the four limits."""
    gp, gm = tgamma1pm1_pair(v)
    spv = math.sin(math.pi * v)
    spv2 = math.sin(math.pi * v / 2)
    xp = (x / 2) ** v

    a = math.log(x / 2)
    sigma = -a * v

    def small(t: float) -> bool:
        return t == 0.0 if narrow_guards else abs(t) < EPS

    d = 1.0 if small(sigma) else math.sinh(sigma) / sigma
    e = v * math.pi * math.pi / 2 if small(v) else 2 * spv2 * spv2 / v

    denom = (1 + gp) * (1 + gm) * 2
    g1 = -EULER if small(v) else (gp - gm) / (denom * v)
    g2 = (2 + gp + gm) / denom
    vspv = 1 / math.pi if small(v) else v / spv

    f = (g1 * math.cosh(sigma) - g2 * a * d) * 2 * vspv

    p = vspv / (xp * (1 + gm))
    q = vspv * xp / (1 + gp)

    g = f + e * q
    h = p
    coef = 1.0
    total = g
    total1 = h

    v2 = v * v
    coef_mult = -x * x / 4

    used = 0
    for k in range(1, MAXIT):
        f = (k * f + p + q) / (k * k - v2)
        p /= k - v
        q /= k + v
        g = f + e * q
        h = p - k * g
        coef *= coef_mult / k
        total += coef * g
        total1 += coef * h
        used = k
        if abs(coef * g) < abs(total) * TOL:
            break

    return -total, -2 * total1 / x, used


def env(x: float, true_val) -> float:
    return float(max(mp.sqrt(mpf(2) / (mp.pi * mpf(x))), abs(true_val)))


def main() -> None:
    print("Temme, envelope-relative eps, |v| <= 1/2 and x <= 2")
    print(f"  {'v':>9}  {'x':>6}  {'Y_v':>9}  {'Y_v+1':>9}  {'terms':>6}")

    worst = 0.0
    worst_k = 0
    for v in [0.0, 1e-12, 1e-6, 0.01, 1.0 / 3.0, 0.25, -1.0 / 3.0, 0.5, -0.5]:
        for x in [0.01, 0.1, 0.5, 1.0, 2.0]:
            y0, y1, k = temme_y(v, x)
            t0 = bessely(mpf(v), mpf(x))
            t1 = bessely(mpf(v) + 1, mpf(x))
            e0 = abs(y0 - float(t0)) / (env(x, t0) * EPS)
            e1 = abs(y1 - float(t1)) / (env(x, t1) * EPS)
            worst = max(worst, e0, e1)
            worst_k = max(worst_k, k)
            print(f"  {v:9.5f}  {x:>6}  {e0:9.2f}  {e1:9.2f}  {k:>6}")

    print(f"\n  worst {worst:.2f} eps, at most {worst_k} terms")

    # 2. Do the guards need to be wide?
    print("\nNarrow guards (`== 0`) against wide (`< eps`): max eps difference")
    diff = 0.0
    for v in [0.0, 1e-300, 1e-30, 1e-17, 1e-16, 1e-15, 1e-8]:
        for x in [0.1, 1.0, 2.0]:
            a0, a1, _ = temme_y(v, x, narrow_guards=False)
            b0, b1, _ = temme_y(v, x, narrow_guards=True)
            t0 = bessely(mpf(v), mpf(x))
            sc = env(x, t0) * EPS
            diff = max(diff, abs(a0 - b0) / sc, abs(a1 - b1) / sc)
    print(f"  {diff:.3e} eps - if this is ~0, `== 0` is enough and the wide guard is noise")

    # 3. Is the |v| <= 1/2 precondition real?
    print("\nOutside the precondition, |v| > 1/2:")
    for v in [0.6, 0.9, 1.5]:
        y0, _, _ = temme_y(v, 1.0)
        t0 = bessely(mpf(v), mpf(1))
        print(f"  v = {v}: {abs(y0 - float(t0)) / (env(1.0, t0) * EPS):.3e} eps")


main()
