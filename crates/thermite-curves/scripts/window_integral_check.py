"""Checks `examples/window_integral_dump.rs` against mpmath.

    cargo run -q -p thermite-curves --example window_integral_dump > integrals.csv
    uv run --with mpmath python scripts/window_integral_check.py integrals.csv

References integrate the textbook definitions (`window_crosscheck.ref`) with `mp.quad` at 40
digits, split at the centre, the knots and the cell, at the exact binary cell bounds. Reports
the worst relative error per window and policy, in units of 2^-52.
"""

import csv
import os
import sys
from collections import defaultdict

import mpmath as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import window_crosscheck as wc  # noqa: E402

mp.mp.dps = 40
KNOTS = {"parzen": [0.5], "tukey05": [0.5], "planck02": [0.6], "mitchell": [0.5]}


def reference(name, R, a, b):
    f = lambda t: wc.ref(name, t, 0, R)
    pts = sorted({-R, R, 0} | {s * k * R for k in KNOTS.get(name, []) for s in (1, -1)})
    pts = [p for p in pts if a < p < b]
    return mp.quad(f, [a] + pts + [b], maxdegree=10)


def magnitude(name, R, a, b):
    """`$\\int |w|$` over the cell: the scale an error is graded against, so a cell whose
    integral cancels to nearly zero across a negative lobe is not graded relative to that."""
    f = lambda t: abs(wc.ref(name, t, 0, R))
    pts = sorted({-R, R, 0} | {s * k * R for k in KNOTS.get(name, []) for s in (1, -1)})
    pts = [p for p in pts if a < p < b]
    return mp.quad(f, [a] + pts + [b], maxdegree=10)


def main(path):
    worst = defaultdict(lambda: [0.0, 0.0, None])
    for r in csv.DictReader(open(path)):
        name = r["name"]
        R, a, b = (mp.mpf(float(r[k])) for k in ("R", "a", "b"))
        inside = b > -R and a < R
        want = reference(name, R, max(a, -R), min(b, R)) if inside else mp.mpf(0)
        scale = magnitude(name, R, max(a, -R), min(b, R)) if inside else mp.mpf(0)
        for j, key in enumerate(("default", "precision")):
            got = mp.mpf(float(r[key]))
            err = abs(got - want) / scale if scale else abs(got)
            err = float(err / mp.mpf(2) ** -52)
            if err > worst[name][j]:
                worst[name][j] = err
                if j == 0:
                    worst[name][2] = (float(a), float(b), mp.nstr(want, 6))
    print(f"{'window':16} {'default':>10} {'precision':>10}   (worst error over the cell's integral of |w|, ulp; worst default cell)")
    for name, (d, p, at) in worst.items():
        print(f"{name:16} {d:10.3g} {p:10.3g}   {at}")


if __name__ == "__main__":
    main(sys.argv[1])
