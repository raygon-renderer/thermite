"""When does the Hankel P/Q asymptotic diverge, and is that predictable from `(nu, x)`?

Boost does not predict it. `hankel_PQ` (`bessel_jy.hpp:43`) TRIES the series and returns a
`bool`, bailing when consecutive terms stop halving (`ok = fabs(mult) < 0.5f`), and the caller
falls through to Steed. A try-and-fail arm is the one shape a packet cannot do cheaply: every
lane would have to agree on whether the attempt succeeded.

If the divergence point is a closed form in `(nu, x)`, the whole thing becomes a compare.

The mechanism, which is standard and worth stating because it makes the answer obvious:

    t_{k+1} / t_k  =  (mu - (2k+1)^2) / ((k+1) * 8x),      mu = 4 nu^2

The numerator grows like `4k^2` and the denominator like `8xk`, so the ratio is about
`k / 2x`: terms shrink while `k < 2x` and grow after. The series is divergent, its LEAST term
sits near `k* = 2x`, and that least term is the floor on achievable accuracy.

Solving `|mu - 4k^2| = 8xk` for the turning point gives, for `k > nu`:

    k* = x + sqrt(x^2 + nu^2)

which is `2x` when `nu << x`, as expected. Two consequences to check here:

  1. the floor should be about `e^{-2x}` for `nu << x`, so the arm is usable once
     `2x > bits * ln 2`;
  2. **Boost bails at `k ~ x`, only HALFWAY to the least term** - its `|mult| < 0.5` test
     trips when `k/(2x) > 1/2`. So Boost gives up while the series is still converging, and
     its Hankel arm should therefore need a noticeably larger `x` than optimal truncation.

A half-integer `nu` is the special case that proves the mechanism: `mu = (2 nu)^2` with
`2 nu` an odd integer, so `mu - (2k+1)^2` is EXACTLY ZERO at `k = nu - 1/2` and the series
terminates rather than diverging. That is the same fact as "half-integer order is
elementary", seen from the asymptotic side.
"""

from __future__ import annotations

import math

import numpy as np
from mpmath import besselj, mp, mpf

mp.dps = 60

EPS64 = float(np.finfo(np.float64).eps)
EPS32 = float(np.finfo(np.float32).eps)


def terms(nu: float, x: float, cap: int = 400):
    """The sequence `a_k / x^k`, plus where Boost would bail."""
    mu = 4.0 * nu * nu
    out = [1.0]
    boost_bail = None
    a = 1.0
    for k in range(1, cap):
        j = 2.0 * k - 1.0
        ratio = (mu - j * j) / (k * 8.0 * x)
        a = a * ratio
        out.append(a)
        # Boost's guard, evaluated on the same sequence.
        if boost_bail is None and abs(ratio) >= 0.5:
            boost_bail = k
        if a == 0.0:
            break  # terminating series - half-integer order
    return out, boost_bail


def least_term(seq):
    """Index and magnitude of the least term - the floor on a divergent series."""
    best_i, best = 0, abs(seq[0])
    for i, t in enumerate(seq):
        if abs(t) < best:
            best_i, best = i, abs(t)
        elif i > 2 and abs(t) > best * 4:
            break  # clearly past the turn
    return best_i, best


def evaluate(nu: float, x: float, stop: int) -> float:
    """P/Q summed to `stop` terms, assembled through the addition formulae."""
    seq, _ = terms(nu, x)
    p = q = 0.0
    for k, a in enumerate(seq[: stop + 1]):
        if k % 2 == 0:
            p += ((-1) ** (k // 2)) * a
        else:
            q += ((-1) ** ((k - 1) // 2)) * a

    c = (mpf(nu) / 2 + mpf(1) / 4) * mp.pi
    cos_c, sin_c = float(mp.cos(c)), float(mp.sin(c))
    sx, cx = math.sin(x), math.cos(x)
    cos_w = cx * cos_c + sx * sin_c
    sin_w = sx * cos_c - cx * sin_c

    return math.sqrt(2.0 / (math.pi * x)) * (p * cos_w - q * sin_w)


def env(x: float, true_val) -> float:
    return float(max(mp.sqrt(mpf(2) / (mp.pi * mpf(x))), abs(true_val)))


def part1_turning_point() -> None:
    print("=" * 88)
    print("1. Is the least term where the closed form says?  k* = x + sqrt(x^2 + nu^2)")
    print("=" * 88)
    print(f"  {'nu':>7}  {'x':>5}  {'k* measured':>12}  {'k* predicted':>13}  "
          f"{'floor':>11}  {'e^-2x':>11}  {'boost bails':>12}")

    for nu in [0.0, 1.0 / 3.0, 2.0 / 3.0, 0.5, 1.0, 5.0]:
        for x in [8, 12, 16, 20, 30, 50]:
            seq, bail = terms(nu, x)
            ki, floor = least_term(seq)
            pred = x + math.sqrt(x * x + nu * nu)
            print(f"  {nu:7.4f}  {x:>5}  {ki:>12}  {pred:13.1f}  {floor:11.2e}  "
                  f"{math.exp(-2 * x):11.2e}  {str(bail):>12}")


def part2_thresholds() -> None:
    print()
    print("=" * 88)
    print("2. Smallest x where the arm reaches 1 eps: optimal truncation vs Boost's bail")
    print("=" * 88)
    print(f"  {'nu':>8}  {'f64 optimal':>12}  {'f64 boost':>10}  {'f32 optimal':>12}  {'f32 boost':>10}")

    for nu in [0.0, 1.0 / 3.0, 0.5, 2.0 / 3.0, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0]:
        row = []
        for eps in (EPS64, EPS32):
            found = {}
            for mode in ("optimal", "boost"):
                for xi in range(2, 121):
                    x = xi * 0.5
                    seq, bail = terms(nu, x)
                    ki, _ = least_term(seq)
                    stop = ki if mode == "optimal" else (bail - 1 if bail else ki)
                    if stop < 1:
                        continue
                    true = besselj(mpf(nu), mpf(x))
                    err = abs(evaluate(nu, x, stop) - float(true)) / (env(x, true) * eps)
                    if err < 1.0:
                        found[mode] = x
                        break
            row.append(found)
        f64, f32 = row
        print(f"  {nu:8.4f}  {f64.get('optimal', float('nan')):12.1f}  "
              f"{f64.get('boost', float('nan')):10.1f}  "
              f"{f32.get('optimal', float('nan')):12.1f}  {f32.get('boost', float('nan')):10.1f}")

    print()
    print(f"  Predicted from the floor alone (e^-2x < eps):  f64 x > {math.log(1/EPS64)/2:.1f}, "
          f"f32 x > {math.log(1/EPS32)/2:.1f}")
    print(f"  Predicted for Boost's k ~ x bail (e^-1.693x < eps):  f64 x > "
          f"{math.log(1/EPS64)/1.693:.1f}, f32 x > {math.log(1/EPS32)/1.693:.1f}")


part1_turning_point()
part2_thresholds()
