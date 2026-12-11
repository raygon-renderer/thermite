# Oracle for the smoothing tests in tests/eval.rs.
# Run: uv run --with scipy --with numpy python smooth_ref.py
import numpy as np
from scipy.interpolate import make_interp_spline, make_splrep, make_splprep

rng = np.random.default_rng(777)
m = 60
x = np.sort(rng.uniform(0.0, 5.0, m))
x[0], x[-1] = 0.0, 5.0
y0 = np.sin(1.3 * x) + 0.1 * x**2 + 0.05 * rng.standard_normal(m)
y1 = np.cos(0.8 * x) - 0.2 * x + 0.05 * rng.standard_normal(m)
w = rng.uniform(0.5, 3.0, m)
xe = np.linspace(0.0, 5.0, 17)


def arr(name, v):
    body = ", ".join(repr(float(a)) for a in v)
    print(f"const SM_{name}: [f64; {len(v)}] = [{body}];")


arr("X", x)
arr("Y0", y0)
arr("Y1", y1)
arr("W", w)
arr("XE", xe)
for tag, s in [("BIG", 1e3), ("MED", 0.3), ("SMALL", 0.05), ("ZERO", 0.0)]:
    # make_splrep rejects s == 0 ("interpolation only"): use the not-a-knot interpolant.
    spl = make_interp_spline(x, y0, k=3) if s == 0.0 else make_splrep(x, y0, w=w, k=3, s=s)
    arr(f"{tag}_KNOTS", spl.t[4:-4])
    arr(f"{tag}_FE", spl(xe))
    print(f"const SM_{tag}_RES: f64 = {float(np.sum((w * (y0 - spl(x))) ** 2))!r};")
for tag, s in [("PMED", 0.5), ("PSMALL", 0.1)]:
    spl, _ = make_splprep([y0, y1], u=x, w=w, k=3, s=s)
    arr(f"{tag}_KNOTS", spl.t[4:-4])
    c = spl.c
    for d in range(2):
        arr(f"{tag}_FE{d}", [float(np.asarray(spl(u))[d]) for u in xe])
    r = sum(float(np.sum((w * (yy - np.array([np.asarray(spl(u))[d] for u in x]))) ** 2)) for d, yy in enumerate([y0, y1]))
    print(f"const SM_{tag}_RES: f64 = {r!r};")
