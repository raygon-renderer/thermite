"""Checks `examples/quadrature_dump.rs` against mpmath.

    cargo run -q -p thermite-quadrature --example quadrature_dump > quad.csv
    uv run --with mpmath python scripts/quadrature_check.py quad.csv

Reports, per integrand, rule and form, the error in ulp of the L1 norm, whether the returned
error estimate bounds the true error, the level reached, the convergence flag, and the
integrand calls.
"""

import csv
import struct
import sys

import mpmath as mp

mp.mp.dps = 40
pi = mp.pi
ONE_THIRD = mp.mpf(1) / 3
REF = {
    "exp": mp.e - 1,
    "cos": mp.mpf(1),
    "runge": 2 * mp.atan(5) / 5,
    "sqrt": mp.mpf(2) / 3,
    "rsqrt": mp.mpf(2),
    "log": mp.mpf(-1),
    "beta_like": mp.beta(2 * ONE_THIRD, 6),
    "pow_m09": mp.mpf(10),
    "exp_m1_over_x": mp.quad(lambda x: mp.exp(-1 / x), [0, 1]),
    "cos30": mp.sin(30) / 30,
    "sin_period": mp.mpf(0),
    "kink": mp.mpf(5) / 18,
    # Infinite intervals (ExpSinh, SinhSinh).
    "inf_exp": mp.mpf(1),
    "inf_x2exp": mp.mpf(2),
    "inf_cauchy": pi / 2,
    "inf_rsqrt_exp": mp.sqrt(pi),
    "inf_slow": mp.mpf(1),
    "inf_exp_left": mp.mpf(1),
    "line_gauss": mp.sqrt(pi),
    "line_cauchy": pi,
    "line_sech": pi,
}
L1 = {k: abs(v) for k, v in REF.items()}
L1["cos30"] = mp.quad(lambda x: abs(mp.cos(30 * x)), [0] + [(2 * k + 1) * pi / 60 for k in range(10)] + [1])
L1["log"] = mp.mpf(1)
L1["sin_period"] = mp.mpf(4)
GAMMA_S = [mp.mpf(0.5), mp.mpf(1.5), mp.mpf(2.5), mp.mpf(3.5)]
EPS = {"f64": mp.mpf(2) ** -52, "f32": mp.mpf(2) ** -23}


def element(ty):
    """The element type of a type tag: `f64`/`f32` portable (one lane), `f64N`/`f32N` native."""
    return ty[:3]


def as_type(x, ty):
    """`x` rounded to the element type, as the example forms its constants."""
    if element(ty) == "f32":
        return mp.mpf(struct.unpack("<f", struct.pack("<f", float(x)))[0])
    return mp.mpf(float(x))


def kink_ref(c):
    v = c * c / 2 + (1 - c) ** 2 / 2
    return v, v


def reference(name, lane, ty):
    # Per-lane cases repeat every 4 lanes, whatever the width.
    lane %= 4
    if name == "gamma":
        s = GAMMA_S[lane]
        v = mp.gammainc(s, 0, 60)
        return v, v
    if name == "isqrt_mid":
        # |x - c|^{-1/2} on [0, 1], c the element nearest 1/3 (the integrand's own constant).
        c = as_type(mp.mpf(1) / 3, ty)
        v = 2 * mp.sqrt(c) + 2 * mp.sqrt(1 - c)
        return v, v
    if name == "kink_lanes":
        return kink_ref(as_type([0.2, 0.4, 0.6, 0.8][lane], ty))
    return REF[name], L1[name]


def main(path):
    print(f"{'integrand':16} {'form':15} {'type':4} {'lane':>4} {'err (ulp of L1)':>16} {'est >= err':>10} {'levels':>6} {'conv':>5} {'calls':>6}")
    for r in csv.DictReader(open(path)):
        want, l1 = reference(r["name"], int(r["lane"]), r["type"])
        got, est = mp.mpf(float(r["value"])), mp.mpf(float(r["error"]))
        err = abs(got - want)
        ulp = err / l1 / EPS[element(r["type"])]
        bound = "yes" if est >= err or ulp < 2 else "NO"
        print(f"{r['name']:16} {r['form']:15} {r['type']:4} {r['lane']:>4} {mp.nstr(ulp, 3):>16} {bound:>10} {r['levels']:>6} {r['converged']:>5} {r['calls']:>6}")


if __name__ == "__main__":
    main(sys.argv[1])
