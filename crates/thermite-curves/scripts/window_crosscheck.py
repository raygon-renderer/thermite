"""Cross-checks `examples/window_dump.rs` against naive mpmath definitions and scipy.

    cargo run -q -p thermite-curves --example window_dump > windows.csv
    uv run --with scipy --with mpmath python scripts/window_crosscheck.py windows.csv

The mpmath references are the textbook formulas in u = |t - c|/R, evaluated at 60 digits at
the exact binary input, so they share none of the kernels' rearrangements. Reports the worst
relative error per window, in units of 2^-52.
"""

import csv
import sys
from collections import defaultdict

import mpmath as mp

mp.mp.dps = 120
pi = mp.pi
EPS = mp.mpf(2) ** -52

T = {
    "hamming": ["0.54", "0.46"],
    "blackman": ["0.42", "0.5", "0.08"],
    "blackmanharris": ["0.35875", "0.48829", "0.14128", "0.01168"],
    "nuttall": ["0.3635819", "0.4891775", "0.1365995", "0.0106411"],
    "nuttall4b": ["0.355768", "0.487396", "0.144232", "0.012604"],
    "flattop": ["0.21557895", "0.41663158", "0.277263158", "0.083578947", "0.006947368"],
    "hft248d": ["1", "1.985844164102", "1.791176438506", "1.282075284005", "0.667777530266",
                "0.240160796576", "0.056656381764", "0.008134974479", "0.000624544650",
                "0.000019808998", "0.000000132974"],
}


T["hft248d_rt"] = T["hft248d"]
T["sft5f"] = ["0.1881", "0.36923", "0.28702", "0.13077", "0.02488"]


def cos_sum(name, u):
    a = [mp.mpf(x) for x in T[name]]
    # Only the a_0 = 1 tables are normalized to unit peak.
    tot = sum(a) if a[0] == 1 else 1
    return sum(ak * mp.cos(pi * k * u) for k, ak in enumerate(a)) / tot


def taylor(u, nbar=4, sll=30):
    A = mp.acosh(mp.mpf(10) ** (mp.mpf(sll) / 20)) / pi
    s2 = mp.mpf(nbar) ** 2 / (A**2 + (nbar - mp.mpf(1) / 2) ** 2)
    F = []
    for m in range(1, nbar):
        num = mp.fprod(1 - mp.mpf(m * m) / s2 / (A**2 + (n - mp.mpf(1) / 2) ** 2) for n in range(1, nbar))
        den = 2 * mp.fprod(1 - mp.mpf(m * m) / (n * n) for n in range(1, nbar) if n != m)
        F.append((-1) ** (m + 1) * num / den)
    w = lambda x: 1 + 2 * sum(f * mp.cos(pi * (m + 1) * x) for m, f in enumerate(F))
    return w(u) / w(0)


def sinc(x):
    return mp.mpf(1) if x == 0 else mp.sin(pi * x) / (pi * x)


def mitchell(x, b, c):
    x = abs(x)
    if x < 1:
        return ((12 - 9 * b - 6 * c) * x**3 + (-18 + 12 * b + 6 * c) * x**2 + (6 - 2 * b)) / 6
    if x < 2:
        return ((-b - 6 * c) * x**3 + (6 * b + 30 * c) * x**2 + (-12 * b - 48 * c) * x + (8 * b + 24 * c)) / 6
    return mp.mpf(0)


def acg(t, c, R, sigma):
    # Wikipedia's form with L = 2R and the centre N/2 at c.
    L = 2 * R
    N = L - 1
    n = t - c + N / 2
    G = lambda x: mp.exp(-(((x - N / 2) / (2 * L * sigma)) ** 2))
    h = -mp.mpf(1) / 2
    return G(n) - G(h) * (G(n + L) + G(n - L)) / (G(h + L) + G(h - L))


def ref(name, t, c, R):
    a = abs(t - c)
    if a > R:
        return mp.mpf(0)
    u = a / R
    s = mp.sqrt(1 - u * u)
    if name in T:
        return cos_sum(name, u)
    third = mp.mpf(1) / 3
    return {
        "rect": lambda: mp.mpf(1),
        "bartlett": lambda: 1 - u,
        "welch": lambda: 1 - u * u,
        "parzen": lambda: 1 - 6 * u**2 + 6 * u**3 if u <= 0.5 else 2 * (1 - u) ** 3,
        "bohman": lambda: (1 - u) * mp.cos(pi * u) + mp.sin(pi * u) / pi,
        "cauchy3": lambda: 1 / (1 + (3 * u) ** 2),
        "hann": lambda: mp.cos(pi * u / 2) ** 2,
        "hann_periodic": lambda: mp.cos(pi * u / 2) ** 2,
        "taylor": lambda: taylor(u),
        "powercos3": lambda: mp.cos(pi * u / 2) ** 3,
        "barthann": lambda: mp.mpf("0.62") - mp.mpf("0.48") * u / 2 + mp.mpf("0.38") * mp.cos(pi * u),
        "tukey05": lambda: mp.mpf(1) if u <= 0.5 else (1 + mp.cos(pi * (u - mp.mpf(0.5)) / mp.mpf(0.5))) / 2,
        "vorbis": lambda: mp.sin(pi / 2 * mp.cos(pi * u / 2) ** 2),
        "lanczos": lambda: sinc(u),
        "gaussian3": lambda: mp.exp(-(a * a) / 18),
        "gengauss": lambda: mp.exp(-mp.mpf(0.5) * (a / 4) ** 3),
        "exponential3": lambda: mp.exp(-a / 3),
        "hannpoisson2": lambda: mp.cos(pi * u / 2) ** 2 * mp.exp(-2 * u),
        # Parameters at their binary values, as the dump passes them.
        "planck02": lambda: planck(R - a, 2 * R * mp.mpf(0.2)),
        "acg01": lambda: acg(t, c, R, mp.mpf(0.1)),
        "avci3": lambda: mp.exp(pi * 3 * (s - 1)),
        "kaiser86": lambda: mp.besseli(0, mp.mpf(8.6) * s) / mp.besseli(0, mp.mpf(8.6)),
        "cosh2": lambda: mp.cosh(2 * pi * s) / mp.cosh(2 * pi),
        "knab2": lambda: (mp.sinh(2 * pi * s) / s if s else 2 * pi) / mp.sinh(2 * pi),
        "i1cosh2": lambda: (mp.besseli(1, 2 * pi * s) / (2 * pi * s) if s else mp.mpf(1) / 2)
        / (mp.besseli(1, 2 * pi) / (2 * pi)),
        "mitchell": lambda: mitchell(t, third, third),
        "catmullrom": lambda: mitchell(t, 0, mp.mpf(1) / 2),
        "lanczos3k": lambda: sinc(t) * sinc(t / 3),
    }[name]()


def planck(d, D):
    if d <= 0:
        return mp.mpf(0)
    if d >= D:
        return mp.mpf(1)
    return 1 / (1 + mp.exp(D / d - D / (D - d)))


def span(samp, length):
    M = mp.mpf(length)
    return {
        "sym": ((M - 1) / 2, (M - 1) / 2),
        "cen": ((M - 1) / 2, M / 2),
        "per": (M / 2, M / 2),
        "c": (0, 1),
        "m": (0, 2),
        "l": (0, 3),
    }[samp]


def scipy_check(rows):
    from scipy.signal import windows as W

    mk = {
        "hann": lambda M: W.hann(M), "hann_periodic": lambda M: W.hann(M, sym=False),
        "hamming": lambda M: W.hamming(M), "blackman": lambda M: W.blackman(M),
        "blackmanharris": lambda M: W.blackmanharris(M), "nuttall": lambda M: W.nuttall(M),
        "flattop": lambda M: W.flattop(M), "bartlett": lambda M: W.bartlett(M),
        "parzen": lambda M: W.parzen(M), "bohman": lambda M: W.bohman(M),
        "barthann": lambda M: W.barthann(M), "tukey05": lambda M: W.tukey(M, 0.5),
        "lanczos": lambda M: W.lanczos(M), "gaussian3": lambda M: W.gaussian(M, 3.0),
        "gengauss": lambda M: W.general_gaussian(M, 1.5, 4.0),
        "exponential3": lambda: None, "kaiser86": lambda M: W.kaiser(M, 8.6),
        "taylor": lambda M: W.taylor(M, 4, 30), "rect": lambda M: W.boxcar(M),
    }
    worst = defaultdict(float)
    for (name, M), pts in rows.items():
        if M == 0 or name not in mk or name == "exponential3":
            continue
        w = mk[name](M)
        for n, (t, v) in enumerate(sorted(pts)):
            worst[name] = max(worst[name], abs(v - w[n]))
    print("\nvs scipy.signal.windows, max abs difference:")
    for k, v in sorted(worst.items()):
        print(f"  {k:16} {v:.2e}")


def main(path):
    rows = defaultdict(list)
    worst = defaultdict(lambda: (mp.mpf(0), None))
    for r in csv.DictReader(open(path)):
        name, M, samp = r["name"], int(r["len"]), r["sampling"]
        t, v = float(r["t"]), float(r["value"])
        rows[(name, M)].append((t, v))
        c, R = span(samp, M)
        want = ref(name, mp.mpf(t), c, R)
        err = abs(mp.mpf(v) - want)
        # The references' own pi-rounding residue at exact zeros, and values below the f64 range.
        if v == 0 and abs(want) < mp.mpf("1e-50"):
            rel = mp.mpf(0)
        elif abs(want) < mp.mpf("1e-300"):
            rel = mp.mpf(0) if abs(v) < 1e-300 else mp.inf
        else:
            rel = err / abs(want)
        key = (name, "cont" if M == 0 else "disc")
        if rel > worst[key][0]:
            worst[key] = (rel, (t, v, mp.nstr(want, 17)))
    print("worst relative error vs mpmath definitions (units of 2^-52):")
    for (name, kind), (rel, at) in sorted(worst.items()):
        print(f"  {name:16} {kind:4} {mp.nstr(rel / EPS, 4):>10}   at {at}")
    scipy_check(rows)


if __name__ == "__main__":
    main(sys.argv[1])
