"""Gonnet 2010's reliability classes, random draws: d0 (a jump), d1 (a kink), d2 (a jump in the
second derivative) and s (|x - a|^{-1/2}) at a uniform in (-1, 1) on [-1, 1], where every
classical error estimator gives false positives; and Waldvogel's W(X) = int_0^X floor(e^t) dt,
X uniform in [2.5, 3.5], whose estimates fail by being exactly 0."""

from common import DRAWS, P, mp, rnd, write


def cases(ty, rng):
    R = lambda x: rnd(x, ty)
    U = lambda lo, hi: mp.mpf(rng.uniform(lo, hi))
    cs = []
    add = cs.append
    for _ in range(DRAWS):
        al = R(U(-1, 1))
        h = [(al, False)]
        add(P("gonnet_d0", -1, 1, lambda x, p: mp.mpf(0) if x < p[0] else mp.mpf(1), p=[al],
              exact=lambda p: 1 - p[0], pts=[al], hints=h))
        add(P("gonnet_d1", -1, 1, lambda x, p: max(x - p[0], mp.mpf(0)), p=[al], exact=lambda p: (1 - p[0]) ** 2 / 2,
              pts=[al], hints=h))
        add(P("gonnet_d2", -1, 1, lambda x, p: max(x - p[0], mp.mpf(0)) ** 2, p=[al],
              exact=lambda p: (1 - p[0]) ** 3 / 3, pts=[al], hints=h))
        add(P("gonnet_s", -1, 1, lambda x, p: 1 / mp.sqrt(abs(x - p[0])), p=[al],
              exact=lambda p: 2 * mp.sqrt(1 + p[0]) + 2 * mp.sqrt(1 - p[0]), pts=[al], hints=[(al, True)],
              near={al: lambda t, p: 1 / mp.sqrt(abs(t))}))
        # W(X) = n X - ln n!, n = floor(e^X). The jumps sit where the test's rounded exp crosses
        # an integer, within an ulp of ln k: slivers of height 1, below the rounding level.
        X = R(U(2.5, 3.5))
        n = int(mp.floor(mp.exp(X)))
        add(P("waldvogel", 0, X, lambda x, p: mp.floor(mp.exp(x)),
              exact=lambda p, n=n, X=X: n * X - mp.log(mp.factorial(n)), pts=[mp.log(k) for k in range(2, n + 1)]))
    for c in cs:
        c.promise = "adaptive"
        # Every integrand here is nonnegative: L1 is the integral (checked against quadrature on
        # the first draws).
        c.l1 = c.exact(c.p)
    # Gonnet's divergence test (his Table III): |x - b|^a on [0, 1], a uniform in [-2, -0.5]:
    # divergent for a <= -1. Integrable draws near -1 are beyond the formats (the area within
    # the smallest offset, d^{a+1}/(a+1), is a fair fraction of the whole), so they promise
    # nothing but honesty, and no false alarm of divergence; draws within 0.005 of -1, where
    # floating point cannot tell the two apart, are redrawn.
    for _ in range(DRAWS):
        a = R(U(-2, -0.5))
        while abs(a + 1) < mp.mpf("0.005"):
            a = R(U(-2, -0.5))
        b = R(U(0, 1))
        if a <= -1:
            add(P("gonnet_pow", 0, 1, lambda x, p: abs(x - p[1]) ** p[0], p=[a, b], hints=[(b, True)],
                  promise="diverge"))
        else:
            c = P("gonnet_pow", 0, 1, lambda x, p: abs(x - p[1]) ** p[0], p=[a, b],
                  exact=lambda p: (p[1] ** (p[0] + 1) + (1 - p[1]) ** (p[0] + 1)) / (p[0] + 1), pts=[b],
                  hints=[(b, True)], near={b: lambda t, p: abs(t) ** p[0]}, promise="none")
            c.l1 = c.exact(c.p)
            add(c)
    return cs


if __name__ == "__main__":
    write("gonnet", cases, header=f"{DRAWS} draws per family.", seed=1, checked=1)
