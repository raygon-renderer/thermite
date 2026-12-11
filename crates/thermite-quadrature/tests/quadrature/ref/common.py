"""Shared machinery for the quadrature problem references (`tests/quadrature/ref/*.py`).

Each class script lists its cases and calls `write`, which computes every reference and writes
`tests/quadrature/tables/<name>.rs`. Run one with

    uv run --with mpmath python crates/thermite-quadrature/tests/quadrature/ref/<name>.py

Sources (notes/quadrature/research/test-suites/): Kahaner 1971 via GSL's CQUAD battery and
Gander-Gautschi (`k*`), Bailey-Jeffrey-Li 2005 (`ba*`), Boost.Math's quadrature tests, SciPy
`_tanhsinh` tests, mpmath, QuadGK.jl, Burkardt `test_int` (QUADPACK book problems), Gonnet 2010
(reliability families d0, d1, d2, s; Waldvogel's function) and the Lyness-Kaganove families as
Gonnet uses them, Genz 1984 (1-D forms, parameter ranges ours).

Every non-integer constant of an integrand is a parameter rounded to the element type here, and
the test forms the integrand from these exact values, so each reference is the exact integral of
the function the test evaluates (up to the test's own rounding of intermediate results).
Endpoints are rounded the same way; an endpoint that must stay below a singularity (pi/2 for
tan) is rounded down. Values: a closed form at the rounded parameters where there is one,
cross-checked against `mp.quad`; else `mp.quad` with every kink, singularity and jump as a
breakpoint, its own error estimate required below 1e-20 of L1. L1 norms by `mp.quad` of |f|
(only a scale).

`promise` is what the test requires beyond honesty (every run: the error estimate bounds the true
error, or the error is at rounding level):
- all: every rule converges.
- ts: tanh-sinh, Auto (both forms) and the planner converge (endpoint singularities).
- auto: Auto (both forms) and the planner converge.
- adaptive: Auto across lanes and the planner converge (subdivision needed).
- planned: the planner, given the case's hints, converges.
- none: no convergence promise (the format or the rules cannot resolve it; derivation inline).
- diverge: the integral diverges; no rule may report convergence.
"""

import math
import random
import struct
from pathlib import Path

import mpmath as mp

mp.mp.dps = 34
INF = mp.inf
PI = mp.pi
# Draws per random family, and the base seed (each family script adds its own offset).
DRAWS = 200
SEED = 20261014


def rnd(x, ty):
    """`x` rounded to the element type (through f64 for f32: any representable value will do,
    the test uses exactly this one)."""
    if ty == "f32":
        return mp.mpf(struct.unpack("<f", struct.pack("<f", float(x)))[0])
    return mp.mpf(float(x))


def below(x, ty):
    """The largest element-type value at or below `x`."""
    r = rnd(x, ty)
    if r > x:
        if ty == "f32":
            bits = struct.unpack("<I", struct.pack("<f", float(r)))[0] - 1
            r = mp.mpf(struct.unpack("<f", struct.pack("<I", bits))[0])
        else:
            r = mp.mpf(math.nextafter(float(r), -math.inf))
    assert r <= x
    return r


class P:
    """One problem case. `f(x, p)` is the integrand exactly as the test forms it, with the
    rounded parameters `p`; `near[s](t, p) = f(s + t)` with `t` exact, for a strong singularity
    at `s != 0` (mp's `s + t` would round to `s`), used by the reference only. `hints` are the
    planner's breakpoints `(x, singular)`; `sa`, `sb` mark the ends singular for it."""

    def __init__(self, name, a, b, f, p=(), exact=None, pts=(), grid=16, sa=False, sb=False, hints=(),
                 promise="all", near=None, unchecked=False, l1=None):
        self.name, self.a, self.b, self.f = name, a, b, f
        self.p = list(p)
        self.exact, self.pts, self.grid = exact, list(pts), grid
        self.sa, self.sb, self.hints, self.promise = sa, sb, list(hints), promise
        self.near = dict(near or {})
        self.unchecked, self.l1 = unchecked, l1


def finite_split(a, b, pts, grid):
    xs = sorted(set([a, b] + [x for x in pts if a < x < b]))
    out = [xs[0]]
    for lo, hi in zip(xs, xs[1:]):
        for k in range(1, grid):
            out.append(lo + (hi - lo) * k / grid)
        out.append(hi)
    return out


def far(x, sign):
    """Points growing geometrically from `x` toward `sign * inf`, to `2^960`: a slow algebraic
    tail (`x^-1.1`) keeps area far out, and what is left past `2^960` is negligible here."""
    return [x + sign * mp.mpf(2) ** (4 * k) for k in range(1, 241)]


def split(a, b, pts, grid):
    if a == -INF and b == INF:
        inner = finite_split(mp.mpf(-1), mp.mpf(1), pts, grid)
        return [-INF] + far(inner[0], -1)[::-1] + inner + far(inner[-1], 1) + [INF]
    if b == INF:
        hi = max([a + 1] + [x + 1 for x in pts])
        inner = finite_split(a, hi, pts, grid)
        return inner + far(inner[-1], 1) + [INF]
    if a == -INF:
        lo = min([b - 1] + [x - 1 for x in pts])
        inner = finite_split(lo, b, pts, grid)
        return [-INF] + far(inner[0], -1)[::-1] + inner
    return finite_split(a, b, pts, grid)


def ladder(g):
    """Offsets `2^{-16k}` toward a singular point `g`, k up to 500: mp.quad's tanh-sinh reaches
    only so close to an end, and an `x^-0.99` singularity keeps area there. At a nonzero `g` they
    stop where `g +- d` would round to `g` at the working precision; the strong singularities
    away from 0 are integrated in offset form instead (`near`)."""
    out = []
    for k in range(1, 501):
        d = mp.mpf(2) ** (-16 * k)
        if g != 0 and d < abs(g) * mp.mpf(2) ** (8 - mp.mp.prec):
            break
        out.append(d)
    return out


def short_ladder(g):
    """The first rungs of `ladder`, to `2^-64`: enough for the rounding sensitivity, which is a
    scale only (and costly per point)."""
    return ladder(g)[:4]


def graded(a, b, pts, grid, geo, rungs=ladder):
    """`split`, plus the `rungs` points around each singular point in `geo`."""
    s = split(a, b, pts, grid)
    extra = [x for g in geo for d in rungs(g) for x in (g - d, g + d) if a < x < b]
    if not extra:
        return s
    inner = sorted(set([x for x in s if x not in (-INF, INF)] + extra))
    return ([-INF] if s[0] == -INF else []) + inner + ([INF] if s[-1] == INF else [])


def geo_points(c):
    g = [x for x, s in c.hints if s]
    if c.sa and c.a != -INF:
        g.append(c.a)
    if c.sb and c.b != INF:
        g.append(c.b)
    return g


def sensitivity(h):
    """`t -> |t h'(t)|`: how much `h` moves when its argument is rounded (relative error ~eps)."""

    def s(t):
        if t == 0:
            return mp.mpf(0)
        with mp.workdps(mp.mp.dps + 20):
            return abs(t * mp.diff(h, t))

    return s


def integrate(c, kind, grid, maxdegree):
    """`(integral, error)` over the case of `f` (`kind` "value"), `|f|` ("abs"), or the rounding
    sensitivity `|x f'(x)|` ("sens"; in offset form `|t f'(t)|`, the offset being what is
    rounded there): around each point in `c.near` in offset form, the rest directly."""
    wrap = {
        "value": lambda h: h,
        "abs": lambda h: (lambda t: abs(h(t))),
        "sens": sensitivity,
    }[kind]
    f = wrap(lambda x: c.f(x, c.p))
    rungs = short_ladder if kind == "sens" else ladder
    total, err = mp.mpf(0), mp.mpf(0)
    # A rounded hint next to the exact singularity is the same point.
    close = lambda x, s: abs(x - s) <= mp.mpf("1e-10")
    geo = [x for x in geo_points(c) if not any(close(x, s) for s in c.near)]
    fixed = sorted(set(x for x in [c.a, c.b] + c.pts + geo if x not in (-INF, INF)))
    cuts = []
    for s, fn in sorted(c.near.items()):
        r = min([abs(x - s) for x in fixed if not close(x, s)] + [mp.mpf(1)]) / 2
        h = wrap(lambda t, fn=fn: fn(t, c.p))
        for lo, hi in ((-r, mp.mpf(0)), (mp.mpf(0), r)):
            if s + lo < c.a or s + hi > c.b:
                continue
            side = -1 if lo < 0 else 1
            ts = sorted(set([lo, hi] + [side * d for d in rungs(mp.mpf(0)) if d < r]))
            v, e = mp.quad(h, ts, error=True, maxdegree=maxdegree)
            total, err = total + v, err + e
        cuts.append((max(s - r, c.a), min(s + r, c.b)))
    segs, lo = [], c.a
    for x0, x1 in sorted(cuts):
        if x0 > lo:
            segs.append((lo, x0))
        lo = x1
    if lo < c.b:
        segs.append((lo, c.b))
    for lo, hi in segs:
        inner = [x for x in c.pts if lo < x < hi]
        g = [x for x in geo if lo <= x <= hi]
        v, e = mp.quad(f, graded(lo, hi, inner, grid, g, rungs), error=True, maxdegree=maxdegree)
        total, err = total + v, err + e
    if kind == "sens":
        # A jump of height J at x_j moves by ulp(x_j)/2 when x_j's neighbours are rounded.
        for x in c.pts:
            if x in (-INF, INF) or not c.a < x < c.b:
                continue
            d = abs(x) * mp.mpf("1e-25") + mp.mpf("1e-30")
            lo, hi = c.f(x - d, c.p), c.f(x + d, c.p)
            jump = abs(hi - lo)
            if jump > mp.mpf("1e-12") * (abs(lo) + abs(hi)):
                total += abs(x) * jump
    return total, err


def reference(c, full):
    """(value, L1, noise) of a case, all None for a divergent one. Without a closed form,
    `mp.quad`'s error estimate must be below 1e-20 of L1; with one (and `full`), quad must agree
    with it to its own estimate, itself below 1e-10 of L1, which catches a mistyped formula.
    `noise` is the rounding sensitivity `int |x f'(x)|` (see `integrate`): times eps, what
    rounding the nodes alone can move the integral by, which no error estimate sees."""
    if c.promise == "diverge":
        return None, None, None
    if c.unchecked:
        return c.exact(c.p), (c.l1 if c.l1 is not None else INF), mp.mpf(0)
    noise = integrate(c, "sens", 16, 4)[0]
    if c.exact is not None and not full:
        l1 = c.l1 if c.l1 is not None else integrate(c, "abs", max(c.grid, 64), 6)[0]
        return c.exact(c.p), l1, noise
    l1, _ = integrate(c, "abs", max(c.grid, 64), 8)
    if c.l1 is not None:
        # Quad of |f| across many kinks is good to about 1e-8 only; the closed form is exact.
        assert abs(l1 - c.l1) <= mp.mpf("1e-6") * l1, (c.name, l1, c.l1)
        l1 = c.l1
    with mp.workdps(50):
        v, err = integrate(c, "value", c.grid, 10)
    if c.exact is None:
        if not err <= mp.mpf("1e-20") * l1:
            raise ValueError(f"{c.name} {c.p}: quad error {err} at L1 {l1}")
        return v, l1, noise
    e = c.exact(c.p)
    if not (err <= mp.mpf("1e-10") * l1 and abs(e - v) <= max(10 * err, mp.mpf("1e-20") * l1)):
        raise ValueError(f"{c.name} {c.p}: closed form {e} vs quad {v} (quad error {err})")
    return e, l1, noise


def lit(x):
    x = float(x)
    if x == math.inf:
        return "f64::INFINITY"
    if x == -math.inf:
        return "f64::NEG_INFINITY"
    s = repr(x)
    return s if ("." in s or "e" in s) else s + ".0"


def row(c, value, l1, noise):
    p = c.p + [mp.mpf(0)] * (6 - len(c.p))
    assert len(p) == 6
    pts = ", ".join(f"({lit(x)}, {'true' if s else 'false'})" for x, s in c.hints)
    v, l, n = (lit(x) if x is not None else "f64::NAN" for x in (value, l1, noise))
    return (f'    Case {{ name: "{c.name}", a: {lit(c.a)}, b: {lit(c.b)}, p: [{", ".join(lit(x) for x in p)}], '
            f"value: {v}, l1: {l}, noise: {n}, sa: {'true' if c.sa else 'false'}, "
            f"sb: {'true' if c.sb else 'false'}, pts: &[{pts}], promise: Promise::{c.promise.capitalize()} }},")


def write(name, cases, header="", seed=0, checked=3):
    """Writes `tests/quadrature/tables/<name>.rs` from `cases(ty, rng)` for f64 and f32 (the same
    draws for both, `SEED + seed`). Of the cases sharing a name (random draws), the first
    `checked` are quadrature-checked in full and the rest use their closed form (a full check
    costs seconds per case)."""
    out = [f"// Generated by tests/quadrature/ref/{name}.py (mpmath); do not hand-edit."]
    if header:
        out.append(f"// {header}")
    out.append("")
    for ty in ["f64", "f32"]:
        rng = random.Random(SEED + seed)
        out.append("#[rustfmt::skip]")
        out.append(f"const CASES_{ty.upper()}: &[Case] = &[")
        seen = {}
        for c in cases(ty, rng):
            full = seen.get(c.name, 0) < checked
            seen[c.name] = seen.get(c.name, 0) + 1
            out.append(row(c, *reference(c, full)))
            # mp.quad keeps every interval it has seen (and the nodes of any seen twice).
            mp.mp._tanh_sinh.clear()
        out.append("];")
        out.append("")
    path = Path(__file__).resolve().parent.parent / "tables" / f"{name}.rs"
    path.parent.mkdir(exist_ok=True)
    path.write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {path}")
