"""Airy `Ai`, `Bi` and their derivatives, modelled before porting.

Boost's `airy.hpp` is a thin wrapper over fractional-order Bessel, with `zeta = (2/3)|x|^{3/2}`:

    x < 0:  Ai  =  sqrt(-x)/3     (J_{1/3}(zeta) + J_{-1/3}(zeta))
            Bi  =  sqrt(-x/3)     (J_{-1/3}(zeta) - J_{1/3}(zeta))
            Ai' = -x/3            (J_{2/3}(zeta) - J_{-2/3}(zeta))
            Bi' = -x/sqrt(3)      (J_{2/3}(zeta) + J_{-2/3}(zeta))

    x > 0:  Ai  =  sqrt(x/3)/pi    K_{1/3}(zeta)
            Bi  =  sqrt(x/3)      (I_{-1/3}(zeta) + I_{1/3}(zeta))
            Ai' = -x/(sqrt(3) pi)  K_{2/3}(zeta)
            Bi' =  x/sqrt(3)      (I_{-2/3}(zeta) + I_{2/3}(zeta))

Boost's own comment says why `Ai` goes through `K` rather than the `I` difference: "although we
can calculate ai from j1 and j2, the accuracy is horrible as we're subtracting two very large
values". `Bi` uses the `I` **sum**, which has no such problem.

Questions this script answers before any Rust is written:

1. Does the `x < 0` branch cancel? Two of the four combinations there are differences, and
   `J_{1/3}` and `J_{-1/3}` are the same size, so the answer is not obviously no.
2. Can one Bessel evaluation serve both signs of the order? `bessel_jy_real` returns
   `(J_nu, Y_nu)` in one pass and `J_{-nu} = J cos(nu pi) - Y sin(nu pi)`; `bessel_ik_real`
   returns `(I_nu, K_nu)` and `I_{-nu} = I_nu + (2/pi) sin(nu pi) K_nu`. If those hold to full
   accuracy it halves the work.
3. Where does the small-`x` series have to take over? `zeta -> 0` as `x -> 0`, and the Bessel
   seeds go through `(zeta/2)^nu`, so `Ai(0)` is a `0 * inf` away from being wrong.
4. What is the useful range before `Ai` underflows and `Bi` overflows, and does a **scaled**
   pair (which Boost does not ship) extend it usefully?
"""

import math

from mpmath import airyai, airybi, besseli, besselj, besselk, bessely, mp, mpf

mp.dps = 60

EPS = 2.0**-52
THIRD = 1.0 / 3.0
TWOTHIRD = 2.0 / 3.0
SQRT3 = math.sqrt(3.0)


def rel(got, want):
    if want == 0:
        return 0.0 if got == 0 else float("inf")
    return abs((got - want) / want)


# --------------------------------------------------------------------------------------
# stand-ins for the shipped kernels, at working precision
# --------------------------------------------------------------------------------------
def jy(nu, x):
    """What `bessel_jy_real` returns: (J_nu(x), Y_nu(x)), rounded to double."""
    return float(besselj(mpf(nu), mpf(x))), float(bessely(mpf(nu), mpf(x)))


def ik_scaled(nu, x):
    """What `bessel_ik_real` returns with SCALED: (e^-x I_nu(x), e^x K_nu(x))."""
    return (
        float(besseli(mpf(nu), mpf(x)) * mp.e ** (-mpf(x))),
        float(besselk(mpf(nu), mpf(x)) * mp.e ** mpf(x)),
    )


def j_minus(nu, j, y):
    """J_{-nu} from one (J_nu, Y_nu) pair - the rotation, in double."""
    c, s = math.cos(nu * math.pi), math.sin(nu * math.pi)
    return j * c - y * s


def i_minus_scaled(nu, i_s, k_s, x):
    """e^-x I_{-nu} from one scaled (I_nu, K_nu) pair."""
    return i_s + (2 / math.pi) * math.sin(nu * math.pi) * k_s * math.exp(-2 * x)


# --------------------------------------------------------------------------------------
# 1. the negative branch, and whether its two differences cancel
# --------------------------------------------------------------------------------------
def negative_branch(x, one_pass=True):
    """(Ai, Bi, Ai', Bi') for x < 0. `one_pass` uses the rotation instead of a second call."""
    ax = -x
    zeta = TWOTHIRD * ax * math.sqrt(ax)

    j1, y1 = jy(THIRD, zeta)
    j2, y2 = jy(TWOTHIRD, zeta)

    if one_pass:
        jm1 = j_minus(THIRD, j1, y1)
        jm2 = j_minus(TWOTHIRD, j2, y2)
    else:
        jm1 = jy(-THIRD, zeta)[0]
        jm2 = jy(-TWOTHIRD, zeta)[0]

    root = math.sqrt(ax)
    ai = root * (j1 + jm1) / 3
    bi = math.sqrt(ax / 3) * (jm1 - j1)
    aip = ax * (j2 - jm2) / 3
    bip = ax * (j2 + jm2) / SQRT3
    return ai, bi, aip, bip


# --------------------------------------------------------------------------------------
# 2. the positive branch
# --------------------------------------------------------------------------------------
def positive_branch(x):
    """(Ai, Bi, Ai', Bi') for x > 0, unscaled. One ik pass per order."""
    zeta = TWOTHIRD * x * math.sqrt(x)
    ez = math.exp(-zeta)

    i1s, k1s = ik_scaled(THIRD, zeta)
    i2s, k2s = ik_scaled(TWOTHIRD, zeta)

    im1s = i_minus_scaled(THIRD, i1s, k1s, zeta)
    im2s = i_minus_scaled(TWOTHIRD, i2s, k2s, zeta)

    ai = math.sqrt(x / 3) / math.pi * (k1s * ez)
    aip = -x / (SQRT3 * math.pi) * (k2s * ez)
    bi = math.sqrt(x / 3) * ((im1s + i1s) / ez)
    bip = x / SQRT3 * ((im2s + i2s) / ez)
    return ai, bi, aip, bip


def main():
    print("=" * 78)
    print("1. the NEGATIVE branch: does the one-pass rotation hold, and do the")
    print("   differences cancel? (Bi is J_{-1/3} - J_{1/3}, Ai' is J_{2/3} - J_{-2/3})")
    print("=" * 78)
    print(f"  {'x':>10}  {'Ai':>10} {'Bi':>10} {'Aip':>10} {'Bip':>10}   {'2-pass Bi':>10}")
    for x in [-1e-4, -0.5, -1.0, -2.0, -5.0, -10.0, -50.0, -300.0, -1e4]:
        g1 = negative_branch(x, one_pass=True)
        g2 = negative_branch(x, one_pass=False)
        w = [float(f(mpf(x))) for f in (airyai, airybi, airyai, airybi)]
        w[2] = float(mp.diff(airyai, mpf(x)))
        w[3] = float(mp.diff(airybi, mpf(x)))
        errs = [rel(a, b) / EPS for a, b in zip(g1, w)]
        e2 = rel(g2[1], w[1]) / EPS
        print(
            f"  {x:10.4g}  {errs[0]:10.2f} {errs[1]:10.2f} {errs[2]:10.2f} {errs[3]:10.2f}   {e2:10.2f}"
        )

    print()
    print("=" * 78)
    print("2. the POSITIVE branch, one ik pass per order")
    print("=" * 78)
    print(f"  {'x':>10}  {'Ai':>10} {'Bi':>10} {'Aip':>10} {'Bip':>10}    true Ai")
    for x in [1e-4, 0.01, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0, 100.0, 103.0]:
        g = positive_branch(x)
        w = [
            float(airyai(mpf(x))),
            float(airybi(mpf(x))),
            float(mp.diff(airyai, mpf(x))),
            float(mp.diff(airybi, mpf(x))),
        ]
        errs = [rel(a, b) / EPS for a, b in zip(g, w)]
        print(
            f"  {x:10.4g}  {errs[0]:10.2f} {errs[1]:10.2f} {errs[2]:10.2f} {errs[3]:10.2f}    {w[0]:.3e}"
        )

    print()
    print("=" * 78)
    print("3. near zero, where zeta -> 0 and the Bessel seeds go through (zeta/2)^nu")
    print("=" * 78)
    ai0 = float(airyai(0))
    bi0 = float(airybi(0))
    aip0 = float(mp.diff(airyai, 0))
    bip0 = float(mp.diff(airybi, 0))
    print(f"  Ai(0)  = {ai0!r}   Bi(0)  = {bi0!r}")
    print(f"  Ai'(0) = {aip0!r}   Bi'(0) = {bip0!r}")
    for x in [1e-2, 1e-3, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12, 1e-16]:
        for sgn in (1, -1):
            xx = sgn * x
            g = positive_branch(xx) if sgn > 0 else negative_branch(xx)
            w = [
                float(airyai(mpf(xx))),
                float(airybi(mpf(xx))),
                float(mp.diff(airyai, mpf(xx))),
                float(mp.diff(airybi, mpf(xx))),
            ]
            errs = [rel(a, b) / EPS for a, b in zip(g, w)]
            print(f"  x = {xx:12.3e}   Ai {errs[0]:9.1f}  Bi {errs[1]:9.1f}  Ai' {errs[2]:9.1f}  Bi' {errs[3]:9.1f}")

    print()
    print("=" * 78)
    print("4. range: where Ai underflows and Bi overflows, and what a SCALED pair would buy")
    print("=" * 78)
    for x in [100.0, 103.0, 104.0, 280.0, 300.0, 1e4, 1e6]:
        ai = airyai(mpf(x))
        bi = airybi(mpf(x))
        zeta = TWOTHIRD * mpf(x) * mp.sqrt(mpf(x))
        print(
            f"  x = {x:9.3g}   zeta = {float(zeta):11.4g}   Ai = {mp.nstr(ai, 3):>12}"
            f"   Bi = {mp.nstr(bi, 3):>12}"
            f"   {'Ai UNDERFLOWS' if ai < mpf('2.2e-308') else ''}"
            f" {'Bi OVERFLOWS' if bi > mpf('1.7e308') else ''}"
        )


if __name__ == "__main__":
    main()
