# Oracle for the GCV smoothing tests in tests/eval.rs.
# Run: uv run --with scipy --with numpy python gcv_ref.py
import numpy as np
from scipy.interpolate import make_smoothing_spline

rng = np.random.default_rng(4242)
n = 40
x = np.sort(rng.uniform(0.0, 4.0, n))
x[0], x[-1] = 0.0, 4.0
y = np.sin(1.7 * x) + 0.3 * x + 0.15 * rng.standard_normal(n)
w = rng.uniform(0.5, 2.5, n)
xe = np.linspace(0.0, 4.0, 13)


def arr(name, v):
    body = ", ".join(repr(float(a)) for a in v)
    print(f"const GC_{name}: [f64; {len(v)}] = [{body}];")


def score(lam):
    g = make_smoothing_spline(x, y, w=w, lam=lam)(x)
    tr = 0.0
    for i in range(n):
        e = np.zeros(n)
        e[i] = 1.0
        tr += make_smoothing_spline(x, e, w=w, lam=lam)(x[i])
    return float(np.mean((y - g) ** 2) / (1.0 - tr / n) ** 2)


arr("X", x)
arr("Y", y)
arr("W", w)
arr("XE", xe)
for tag, lam in [("TINY", 1e-9), ("MED", 1e-2), ("HUGE", 1e3)]:
    arr(f"{tag}_FE", make_smoothing_spline(x, y, w=w, lam=lam)(xe))
spl = make_smoothing_spline(x, y, w=w, lam=None)
# scipy's lambda is not exposed: recover it by minimizing the score over a log grid
# and polishing, then confirm the fitted values match scipy's own.
from scipy.optimize import minimize_scalar
r = minimize_scalar(lambda t: score(10.0 ** t), bounds=(-8, 3), method="bounded", options={"xatol": 1e-10})
lam = float(10.0 ** r.x)
d = np.max(np.abs(make_smoothing_spline(x, y, w=w, lam=lam)(xe) - spl(xe)))
print(f"// recovered lambda {lam!r}, max |diff| vs scipy lam=None: {d:.3e}, n = {n} (bound is {n})")
print(f"const GC_LAM: f64 = {lam!r};")
print(f"const GC_SCORE: f64 = {score(lam)!r};")
arr("GCV_FE", spl(xe))
