# Oracle for the lsq tests in tests/eval.rs.
# Run: uv run --with scipy --with numpy python lsq_ref.py
import numpy as np
from scipy.interpolate import make_lsq_spline

rng = np.random.default_rng(12345)
breaks = np.array([0.0, 0.7, 1.1, 2.5, 3.0, 4.6, 5.0])
m = 41
x = np.sort(rng.uniform(0.0, 5.0, m))
x[0], x[-1] = 0.0, 5.0
y = np.sin(1.3 * x) + 0.1 * x**2 + 0.05 * rng.standard_normal(m)
w = rng.uniform(0.5, 3.0, m)
t = np.r_[[breaks[0]] * 3, breaks, [breaks[-1]] * 3]
spl = make_lsq_spline(x, y, t, k=3, w=w)
xe = np.array([0.0, 0.35, 0.7, 0.9, 1.1, 1.8, 2.5, 2.75, 3.0, 3.8, 4.6, 4.8, 5.0])
fe = spl(xe)
res = float(np.sum((w * (y - spl(x))) ** 2))


def arr(name, v):
    body = ", ".join(repr(float(a)) for a in v)
    print(f"const LSQ_{name}: [f64; {len(v)}] = [{body}];")


arr("X", x)
arr("Y", y)
arr("W", w)
arr("XE", xe)
arr("FE", fe)
print(f"const LSQ_RES: f64 = {res!r};")
