"""References for `tests/quadrature.rs`, printed as Rust literals.

    uv run --with mpmath python crates/thermite-quadrature/tests/quadrature_ref.py

Each integral is taken at the parameters the test forms in its own element type (endpoints
and constants rounded to f64 or f32), in closed form where there is one, else `mp.quad` with
the integrand's kinks and sign changes as breakpoints. L1 norms by `mp.quad` the same way.
"""

import struct

import mpmath as mp

mp.mp.dps = 50


def rnd(x, ty):
    """`x` rounded to the element type."""
    if ty == "f32":
        return mp.mpf(struct.unpack("<f", struct.pack("<f", float(x)))[0])
    return mp.mpf(float(x))


def battery(ty):
    third = rnd(mp.mpf(1) / 3, ty)
    p13 = rnd(-mp.mpf(1) / 3, ty)
    p09 = rnd(mp.mpf("-0.9"), ty)
    hp = rnd(mp.pi / 2, ty)
    tp = rnd(2 * mp.pi, ty)
    # (name, a, b, f, value, breakpoints of |f|: empty or None if f keeps one sign)
    cases = [
        ("exp", 0, 1, mp.exp, mp.e - 1, []),
        ("cos", 0, hp, mp.cos, mp.sin(hp), [mp.pi / 2] if hp > mp.pi / 2 else []),
        ("runge", -1, 1, lambda x: 1 / (1 + 25 * x * x), 2 * mp.atan(5) / 5, None),
        ("sqrt", 0, 1, mp.sqrt, mp.mpf(2) / 3, []),
        ("rsqrt", 0, 1, lambda x: 1 / mp.sqrt(x), mp.mpf(2), []),
        ("log", 0, 1, mp.log, mp.mpf(-1), []),
        ("beta_like", 0, 1, lambda x: (1 - x) ** 5 * x**p13, mp.beta(p13 + 1, 6), None),
        ("pow_m09", 0, 1, lambda x: x**p09, 1 / (p09 + 1), []),
        ("exp_m1_over_x", 0, 1, lambda x: mp.exp(-1 / x), mp.exp(-1) - mp.e1(1), []),
        ("cos30", 0, 1, lambda x: mp.cos(30 * x), mp.sin(30) / 30, [(2 * k + 1) * mp.pi / 60 for k in range(10)]),
        ("sin_period", 0, tp, mp.sin, 1 - mp.cos(tp), [mp.pi] + ([2 * mp.pi] if tp > 2 * mp.pi else [])),
        ("kink", 0, 1, lambda x: abs(x - third), third**2 / 2 + (1 - third) ** 2 / 2, [third]),
    ]
    rows = []
    for name, a, b, f, v, bp in cases:
        # One sign: L1 = |value| (quad misjudges x^-0.9's area by 4e-6).
        l1 = mp.quad(lambda x: abs(f(x)), [a] + bp + [b]) if bp else abs(v)
        rows.append((name, v, l1))
    # |x - c|^{-1/2} on [0, 1], c = 1/3 rounded.
    v = 2 * mp.sqrt(third) + 2 * mp.sqrt(1 - third)
    rows.append(("isqrt_mid", v, v))
    return rows


def main():
    for ty in ["f64", "f32"]:
        print(f"// {ty}: (value, L1)")
        for name, v, l1 in battery(ty):
            print(f"    ({float(v)!r}, {float(l1)!r}), // {name}")
        cs = [rnd(c, ty) for c in ["0.2", "0.4", "0.6", "0.8"]]
        kinks = [c * c / 2 + (1 - c) ** 2 / 2 for c in cs]
        print(f"// {ty} kink per lane at 0.2, 0.4, 0.6, 0.8: {[float(k) for k in kinks]!r}")
    # Gamma(s) truncated at 60, s exact in both types.
    print("// gamma(s, 0, 60), s = 0.5, 1.5, 2.5, 3.5:", [float(mp.gammainc(s, 0, 60)) for s in [0.5, 1.5, 2.5, 3.5]])


if __name__ == "__main__":
    main()
