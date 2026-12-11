"""Modified Bessel `I_nu` / `K_nu` at arbitrary real order, modelled before porting.

This is the arm Airy turns out to need. Boost's `airy.hpp` evaluates `Ai`/`Bi` for `x > 0`
through `cyl_bessel_k(1/3, p)` and `cyl_bessel_i(+-1/3, p)`, not through `J`, so the
fractional-order machinery already shipped in `generic/bessel_nu.rs` (which covers `J`/`Y`
only) does not reach it. The `x < 0` branch does use `J_{+-1/3}` and is already covered.

Port target: `reference/boost-math/include/boost/math/special_functions/detail/bessel_ik.hpp`
- `temme_ik` (:83), `CF1_ik` (:163), `CF2_ik` (:207), assembled in `bessel_ik` (:296).

What this script answers, in order:

1. Does the assembled algorithm reach full binary64 accuracy at the Airy orders, in double
   arithmetic, over the whole range Airy needs?
2. Where do the two `K` arms actually split? Boost uses `x <= 2` for Temme and CF2 above.
3. Is Boost's small-`z` series arm for `I` (taken when `x/v < 0.25`) critical, or is the
   Wronskian route good enough everywhere? A whole arm is worth deleting if it is not needed,
   because a vector packet pays for every arm any lane takes.
4. What do the iteration counts look like, and where do they explode?

Everything below runs in **double** and is graded against mpmath at 60 digits. Helper
functions the kernel would call (`tgamma1pm1`, `sin_pi`) are supplied at high precision and
rounded once, so what is measured is the algorithm's own error and not a stand-in's - the
`model_temme.py` landmine, where the model's own `tgamma1pm1` collapsed and nearly drove a
design decision.

Scaling: everything is carried in the crate's SCALED convention, `(e^{-x} I, e^{x} K)`, since
that is what `CF2_ik` produces natively and what the Wronskian then returns for free.
"""

import math

from mpmath import besseli, besselk, mp, mpf
from mpmath import gamma as mp_gamma
from mpmath import sinpi as mp_sinpi

mp.dps = 60

EPS = 2.0**-52
TINY = math.sqrt(2.2250738585072014e-308)
MAXIT = 1000


# --------------------------------------------------------------------------------------
# helpers the Rust kernel already has, supplied exactly so they are not what is measured
# --------------------------------------------------------------------------------------
def tgamma1pm1(v):
    """Gamma(1+v) - 1, correctly rounded. Rust has `tgamma1pm1_pair` at ~1 ulp."""
    return float(mp_gamma(1 + mpf(v)) - 1)


def sin_pi(v):
    return float(mp_sinpi(mpf(v)))


# --------------------------------------------------------------------------------------
# the three pieces
# --------------------------------------------------------------------------------------
def temme_ik(v, x):
    """K_v, K_{v+1} for |x| <= 2, |v| <= 1/2. UNSCALED - the series is in x, not e^x.

    Boost `bessel_ik.hpp:83`. Structurally the twin of `temme_jy`: same `gamma1`/`gamma2`
    limits, same `coef` chain, different combination.
    """
    gp = tgamma1pm1(v)
    gm = tgamma1pm1(-v)

    a = math.log(x / 2)
    b = math.exp(v * a)
    sigma = -a * v

    c = 1.0 if abs(v) < EPS else sin_pi(v) / (v * math.pi)
    d = 1.0 if abs(sigma) < EPS else math.sinh(sigma) / sigma

    gamma1 = -0.5772156649015328606 if abs(v) < EPS else (0.5 / v) * (gp - gm) * c
    gamma2 = (2 + gp + gm) * c / 2

    p = (gp + 1) / (2 * b)
    q = (1 + gm) * b / 2
    f = (math.cosh(sigma) * gamma1 + d * (-a) * gamma2) / c
    h = p
    coef = 1.0
    total = coef * f
    total1 = coef * h

    for k in range(1, MAXIT):
        f = (k * f + p + q) / (k * k - v * v)
        p /= k - v
        q /= k + v
        h = p - k * f
        coef *= x * x / (4 * k)
        total += coef * f
        total1 += coef * h
        if abs(coef * f) < abs(total) * EPS:
            break

    return total, 2 * total1 / x, k


def cf1_ik(v, x):
    """I_{v+1}/I_v by modified Lentz. Boost `bessel_ik.hpp:163`.

    Note this is the SAME fraction as `cf1_j_ratio` in `bessel_nu.rs` with `a = +1` instead
    of `-1`, and with no sign chain: every convergent is positive, because `I` does not
    oscillate. That is one fewer piece of state than the J version needs.
    """
    tol = 2 * EPS
    C = f = TINY
    D = 0.0
    for k in range(1, MAXIT):
        b = 2 * (v + k) / x
        C = b + 1.0 / C
        D = b + D
        if C == 0:
            C = TINY
        if D == 0:
            D = TINY
        D = 1 / D
        delta = C * D
        f *= delta
        if abs(delta - 1) <= tol:
            break
    return f, k


def cf2_ik_scaled(v, x):
    """e^x K_v, e^x K_{v+1} for x > 1. Boost `bessel_ik.hpp:207`.

    Thompson and Barnett's `z1/z0 = U(v+3/2, 2v+1, 2x)/U(v+1/2, 2v+1, 2x)`, carried alongside
    a series `S` that accumulates the normalisation. Boost forms
    `Kv = sqrt(pi/(2x)) e^{-x} / S`; the `e^{-x}` is an explicit factor, so the SCALED value
    `sqrt(pi/(2x))/S` is the native one and the unscaled form is the one paying an
    exponential. That is the opposite of the small-x arm.
    """
    tol = EPS
    a = v * v - 0.25
    b = 2 * (x + 1)
    D = 1 / b
    f = delta = D
    prev = 0.0
    current = 1.0
    Q = C = -a
    S = 1 + Q * delta

    for k in range(2, MAXIT):
        a -= 2 * (k - 1)
        b += 2
        D = 1 / (b + a * D)
        delta *= b * D - 1
        f += delta

        q = (prev - (b - 2) * current) / a
        prev = current
        current = q
        C *= -a / k
        Q += C * q
        S += Q * delta

        # Boost's renormalisation, for narrow-exponent types. Kept in the model to check
        # whether a binary64 port ever needs it.
        if q < EPS:
            C *= q
            prev /= q
            current /= q
            q = 1.0

        if abs(Q * delta) < abs(S) * tol:
            break

    kv = math.sqrt(math.pi / (2 * x)) / S
    kv1 = kv * (0.5 + v + x + (v * v - 0.25) * f) / x
    return kv, kv1, k


def i_small_z_scaled(v, x):
    """e^{-x} I_v(x) by the ascending series. Boost `bessel_ik.hpp:59`.

    All terms positive, so unlike the `J` series there is no cancellation at any x - the cost
    is only the trip count, which grows like x^2/4.
    """
    prefix = math.pow(x / 2, v) / math.gamma(v + 1)
    term = 1.0
    total = 0.0
    mult = x * x / 4
    for k in range(1, MAXIT):
        total += term
        term *= mult / k
        term /= k + v
        if abs(term) < abs(total) * EPS:
            break
    return prefix * total * math.exp(-x), k


# --------------------------------------------------------------------------------------
# the assembly
# --------------------------------------------------------------------------------------
def bessel_ik_scaled(v, x, small_z_arm=True):
    """(e^{-x} I_v(x), e^x K_v(x)) at arbitrary real v, x > 0.

    Returns the pair plus an iteration-count dict, so the caller can see which arm ran.
    """
    counts = {}
    reflect = v < 0
    v = abs(v)

    n = round(v)
    u = v - n  # -1/2 <= u <= 1/2

    if x <= 2:
        ku, ku1, counts["temme"] = temme_ik(u, x)
        # Temme's series is unscaled; x <= 2 so the exponential cannot overflow anything.
        e = math.exp(x)
        ku, ku1 = ku * e, ku1 * e
    else:
        ku, ku1, counts["cf2"] = cf2_ik_scaled(u, x)

    # K upward, n steps. Dominant solution, so this is the stable direction and the whole
    # cost is n - the same shape the integer-order K kernel already ships.
    prev, current = ku, ku1
    for k in range(1, n + 1):
        prev, current = current, 2 * (u + k) / x * current + prev
    kv, kv1 = prev, current

    if small_z_arm and v > 0 and x / v < 0.25:
        iv, counts["series"] = i_small_z_scaled(v, x)
    else:
        fv, counts["cf1"] = cf1_ik(v, x)
        # Wronskian: I_v K_{v+1} + I_{v+1} K_v = 1/x. With BOTH K's scaled by e^x the
        # result comes out already scaled by e^{-x} - no exponential is needed for I at all.
        iv = (1 / x) / (kv * fv + kv1)

    if reflect:
        # I_{-v} = I_v + (2/pi) sin(pi v) K_v. In the scaled domain the K term picks up an
        # e^{-2x}, since the two families are scaled in opposite directions.
        iv = iv + (2 / math.pi) * sin_pi(v) * kv * math.exp(-2 * x)

    return iv, kv, counts


# --------------------------------------------------------------------------------------
# grading
# --------------------------------------------------------------------------------------
def reference_scaled(v, x):
    V, X = mpf(v), mpf(x)
    return float(besseli(V, X) * mp.e ** (-X)), float(besselk(V, X) * mp.e**X)


def rel(got, want):
    if want == 0:
        return 0.0 if got == 0 else float("inf")
    return abs((got - want) / want)


def sweep(orders, xs, small_z_arm=True, label=""):
    worst_i = worst_k = 0.0
    worst_i_at = worst_k_at = None
    max_counts = {}

    for v in orders:
        for x in xs:
            gi, gk, counts = bessel_ik_scaled(v, x, small_z_arm)
            wi, wk = reference_scaled(v, x)

            ei, ek = rel(gi, wi) / EPS, rel(gk, wk) / EPS
            if ei > worst_i:
                worst_i, worst_i_at = ei, (v, x)
            if ek > worst_k:
                worst_k, worst_k_at = ek, (v, x)
            for key, n in counts.items():
                max_counts[key] = max(max_counts.get(key, 0), n)

    print(f"{label:<28} I {worst_i:9.2f} eps at {worst_i_at}")
    print(f"{'':<28} K {worst_k:9.2f} eps at {worst_k_at}")
    print(f"{'':<28} max iterations {max_counts}")
    return worst_i, worst_k


def main():
    airy_orders = [1 / 3, 2 / 3, -1 / 3, -2 / 3]
    general_orders = [0.0, 0.1, 0.5, 1.0, 1.5, 2.25, 5.0, 10.5, -0.25, -1.75, -7.5]

    small = [0.01, 0.1, 0.5, 1.0, 1.5, 2.0]
    mid = [2.5, 3.0, 5.0, 8.0, 15.0]
    large = [30.0, 100.0, 745.0, 5000.0, 1e6]

    print("=" * 78)
    print("1. the Airy orders, which is what this arm is being built for")
    print("=" * 78)
    sweep(airy_orders, small + mid + large, label="airy orders, full range")
    sweep(airy_orders, small, label="  x <= 2   (Temme)")
    sweep(airy_orders, mid + large, label="  x >  2   (CF2)")

    print()
    print("=" * 78)
    print("2. general orders, both signs")
    print("=" * 78)
    sweep(general_orders, small + mid + large, label="general orders")

    print()
    print("=" * 78)
    print("3. is Boost's small-z series arm for I critical?")
    print("=" * 78)
    # The arm fires when x/v < 0.25, so it needs a high order and a small x.
    probe_orders = [1 / 3, 2 / 3, 1.5, 5.0, 10.5, 30.25]
    probe_xs = [0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0]
    sweep(probe_orders, probe_xs, small_z_arm=True, label="with the series arm")
    sweep(probe_orders, probe_xs, small_z_arm=False, label="WITHOUT it (CF1 only)")

    print()
    print("=" * 78)
    print("4. where the K arms could split instead of Boost's x = 2")
    print("=" * 78)
    for x in [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0]:
        row = []
        for v in [0.0, 1 / 3, 0.5]:
            u = v - round(v)
            wk = reference_scaled(v, x)[1]
            t, _, tn = temme_ik(u, x)
            temme_err = rel(t * math.exp(x), wk) / EPS if abs(v) <= 0.5 else float("nan")
            c, _, cn = cf2_ik_scaled(u, x)
            cf2_err = rel(c, wk) / EPS if abs(v) <= 0.5 else float("nan")
            row.append(f"v={v:5.3f}: temme {temme_err:8.1f}({tn:3d})  cf2 {cf2_err:10.1f}({cn:3d})")
        print(f"  x = {x:5.2f}   " + "   ".join(row))

    print()
    print("=" * 78)
    print("5. CF1 trip count, which is the O(x) one")
    print("=" * 78)
    for x in [1.0, 5.0, 20.0, 100.0, 745.0, 5000.0]:
        ns = [cf1_ik(v, x)[1] for v in [1 / 3, 2 / 3, 5.0]]
        print(f"  x = {x:8.1f}   CF1 iterations at nu = 1/3, 2/3, 5: {ns}")


if __name__ == "__main__":
    main()
