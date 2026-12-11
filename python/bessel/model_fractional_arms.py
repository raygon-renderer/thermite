"""Do the two table-free arms overlap at fractional order, in f64 and f32?

This decides whether fractional-order Bessel needs Remez at all.

Two arms cover the line at ANY order `nu`, and neither needs a fitted coefficient table -
both generate their terms by a running ratio:

  * the ASCENDING SERIES, `J_nu(x) = sum_k (-1)^k (x/2)^(nu+2k) / (k! Gamma(nu+k+1))`,
    whose terms peak near `k ~ x` at a magnitude of order `e^x/sqrt(x)` while the answer is
    `O(x^-1/2)` - so it burns roughly `x/ln 2 ~ 1.44x` bits to cancellation and dies once
    that exceeds the mantissa.

  * the HANKEL ASYMPTOTIC, `sqrt(2/pi x) (P cos w - Q sin w)`, which is divergent and
    therefore floors at its least term, of order `e^{-2x}`. It gets BETTER with `x`.

If the series' death (`1.44x > mantissa bits`) happens LATER than the asymptotic's floor
drops below eps, the two overlap and there is no gap to fill - so no minimax fit is needed
at any order. If they do not, the gap is exactly the region a table would have to cover.

STATE's landmine already asserts both mechanisms, but its numbers were derived for the
106-bit double-double case, where a gap at roughly `x in [15, 40]` was estimated and its
constants explicitly left unmeasured. This measures them at 53 and 24 bits.

Method: evaluate each arm in the target precision against a 60-digit mpmath oracle, on the
ENVELOPE-RELATIVE contract this project uses for oscillatory functions (dividing by the true
value alone is meaningless at a zero, and `J_nu` has infinitely many).

Phase handling matters and is modelled, not idealized. `w = x - (nu/2 + 1/4) pi` cannot be
formed directly - subtracting an irrational from a large `x` destroys exactly the low bits
that set the phase. The shipped kernel expands through the addition formulae instead, and so
does this, so the measurement reflects what an implementation would actually get.
"""

from __future__ import annotations

import math

import numpy as np
from mpmath import besselj, mp, mpf

mp.dps = 60

# The orders that matter. 1/3 and 2/3 are Airy's; 0 and 1 are controls, where the answer is
# already known from the shipped kernels; 1/2 is elementary and should be near-perfect.
ORDERS = [mpf(1) / 3, mpf(2) / 3, mpf(1) / 2, mpf(0), mpf(1)]

PRECISIONS = {
    "f64": (np.float64, 53, float(np.finfo(np.float64).eps)),
    "f32": (np.float32, 24, float(np.finfo(np.float32).eps)),
}


def envelope(x: float, true_val) -> float:
    """`sqrt(2/pi x)`, the amplitude the oscillation rides on, floored by the true value."""
    env = mp.sqrt(mpf(2) / (mp.pi * mpf(x)))
    return float(max(env, abs(true_val)))


def series_arm(nu: float, x: float, dt) -> float:
    """Ascending series, evaluated entirely in `dt`.

    Seeded from `Gamma(nu+1)` - ONE constant per order, not a table - and advanced by the
    ratio `-(x/2)^2 / ((k+1)(nu+k+1))`, so nothing here scales with the order either.
    """
    nu = dt(nu)
    half = dt(x) / dt(2)
    # The seed's own rounding is part of what is being measured, so it is computed in the
    # target type from a correctly rounded Gamma rather than carried in at high precision.
    term = dt(math.pow(float(half), float(nu)) / math.gamma(float(nu) + 1.0))
    total = term
    hsq = half * half

    for k in range(0, 4000):
        term = dt(-term * hsq / (dt(k + 1) * (nu + dt(k + 1))))
        total = dt(total + term)
        # Stop once the term cannot move the sum. Note this is NOT a convergence guarantee -
        # the sum may already have lost every bit it is going to lose to cancellation.
        if abs(float(term)) <= abs(float(total)) * 1e-40 and k > float(x):
            break

    return float(total)


def hankel_arm(nu: float, x: float, dt) -> float:
    """Hankel asymptotic, truncated at its least term (the best a divergent series can do).

    `a_k(nu) = prod_j (mu - (2j-1)^2) / (k! 8^k)` with `mu = 4 nu^2`, again by running ratio,
    so no table exists at any order. P takes the even `k`, Q the odd.
    """
    nu_f = dt(nu)
    mu = dt(4) * nu_f * nu_f
    xd = dt(x)

    # Terms a_k / x^k, generated until they stop shrinking.
    terms = []
    a = dt(1)
    for k in range(0, 200):
        if k > 0:
            j = dt(2 * k - 1)
            a = dt(a * (mu - j * j) / (dt(k) * dt(8) * xd))
        if k > 0 and abs(float(a)) > abs(float(terms[-1])):
            break  # past the least term; every further term makes it worse
        terms.append(a)

    p = dt(0)
    q = dt(0)
    for k, a in enumerate(terms):
        if k % 2 == 0:
            p = dt(p + dt((-1) ** (k // 2)) * a)
        else:
            q = dt(q + dt((-1) ** ((k - 1) // 2)) * a)

    # The phase, through the addition formulae. `c = (nu/2 + 1/4) pi` is a per-order constant,
    # so its sine and cosine are rounded once; `x`'s own low bits are never subtracted away.
    c = (mpf(nu) / 2 + mpf(1) / 4) * mp.pi
    cos_c, sin_c = dt(float(mp.cos(c))), dt(float(mp.sin(c)))
    sx, cx = dt(math.sin(float(x))), dt(math.cos(float(x)))

    cos_w = dt(cx * cos_c + sx * sin_c)
    sin_w = dt(sx * cos_c - cx * sin_c)

    amp = dt(math.sqrt(2.0 / (math.pi * float(x))))
    return float(dt(amp * (p * cos_w - q * sin_w)))


def main() -> None:
    for prec, (dt, bits, eps) in PRECISIONS.items():
        # Where each arm is PREDICTED to fail, from the two mechanisms alone.
        series_death = bits / 1.4427  # 1.44x bits lost to cancellation
        asym_reach = math.log(1.0 / eps) / 2.0  # e^{-2x} < eps

        print(f"\n{'=' * 78}")
        print(f"{prec}: {bits} bits. Predicted series death x ~ {series_death:.1f}, "
              f"asymptotic usable from x ~ {asym_reach:.1f}")
        print("=" * 78)

        for nu in ORDERS:
            print(f"\n  nu = {float(nu):.6f}")
            print(f"    {'x':>7}  {'series (eps)':>14}  {'hankel (eps)':>14}   verdict")

            last_good_series = None
            first_good_asym = None

            for x in [0.5, 1, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 24, 28, 32, 36, 40, 50, 60]:
                true = besselj(nu, mpf(x))
                scale = envelope(x, true)

                try:
                    s_err = abs(series_arm(float(nu), float(x), dt) - float(true)) / (scale * eps)
                except (OverflowError, ValueError):
                    s_err = float("inf")
                a_err = abs(hankel_arm(float(nu), float(x), dt) - float(true)) / (scale * eps)

                # "Good" is generous on purpose: the question is whether an arm is USABLE,
                # not whether it is optimal. A few eps is fine for a kernel that will be
                # tuned afterwards; the gap question is about orders of magnitude.
                s_ok, a_ok = s_err < 8, a_err < 8
                if s_ok:
                    last_good_series = x
                if a_ok and first_good_asym is None:
                    first_good_asym = x

                verdict = ("series" if s_ok else "") + ("+asym" if a_ok else "")
                print(f"    {x:>7}  {s_err:14.2f}  {a_err:14.2f}   {verdict or 'NEITHER'}")

            if last_good_series is None or first_good_asym is None:
                print("    -> one arm never worked; inconclusive")
            elif first_good_asym <= last_good_series:
                print(f"    -> OVERLAP on [{first_good_asym}, {last_good_series}]: no table needed")
            else:
                print(f"    -> GAP on ({last_good_series}, {first_good_asym}): a fit is required here")


main()


# ---------------------------------------------------------------------------------------
# The gap is real. What can fill it WITHOUT a fitted table?
#
# The series does not fail because it is a bad approximation - it fails because f64 cannot
# hold the intermediate sum. At x = 16 it loses about 19 bits to cancellation, which is fatal
# out of 53 and irrelevant out of 106. So a DOUBLE-DOUBLE ascending series should cross the
# whole gap, at any order, with no table.
#
# That matters for SIMD specifically. The other table-free filler is Steed's method, whose
# CF1 needs `O(x)` iterations - a data-dependent trip count the whole packet pays for. The
# series over a BOUNDED region has a FIXED trip count instead, which is the shape this crate
# keeps choosing.
#
# Modelled with mpmath at 106 bits (double-double's significand) and rounded back to f64, so
# what is measured is the arithmetic, not the algorithm.
# ---------------------------------------------------------------------------------------


def series_dd(nu, x, prec_bits: int = 106):
    """Ascending series carried at `prec_bits`, result rounded to f64. Returns (value, terms)."""
    saved = mp.prec
    mp.prec = prec_bits
    try:
        nu_m, x_m = mpf(nu), mpf(x)
        half = x_m / 2
        term = mp.power(half, nu_m) / mp.gamma(nu_m + 1)
        total = term
        hsq = half * half
        used = 0
        for k in range(0, 4000):
            term = -term * hsq / (mpf(k + 1) * (nu_m + k + 1))
            total += term
            used = k + 1
            if abs(term) <= abs(total) * mpf(2) ** (-prec_bits - 8) and k > float(x):
                break
        return float(total), used
    finally:
        mp.prec = saved


def gap_study() -> None:
    eps = float(np.finfo(np.float64).eps)
    print(f"\n\n{'=' * 78}")
    print("Can a double-double ascending series cross the f64 gap? (106-bit arithmetic)")
    print("=" * 78)
    print(f"  {'nu':>9}  {'x':>5}  {'f64 series':>13}  {'dd series':>11}  {'terms':>6}")

    for nu in [mpf(1) / 3, mpf(2) / 3, mpf(0), mpf(1)]:
        for x in [6, 8, 10, 12, 14, 16, 18, 20]:
            true = besselj(nu, mpf(x))
            scale = envelope(x, true)
            f64_err = abs(series_arm(float(nu), float(x), np.float64) - float(true)) / (scale * eps)
            dd_val, terms = series_dd(nu, x)
            dd_err = abs(dd_val - float(true)) / (scale * eps)
            print(f"  {float(nu):9.6f}  {x:>5}  {f64_err:13.1f}  {dd_err:11.2f}  {terms:>6}")


gap_study()
