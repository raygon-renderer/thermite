"""Extract the J/Y coefficient tables from Boost.Math and emit tables/bessel/jy.rs.

Transcribed by machine on purpose. There are thirty-four arrays and nineteen scalar constants
across the four headers, several near-identical between orders, and this project has already
paid for hand-typed reference values more than once. The script also asserts the structural
facts the Rust side relies on (numerator/denominator pairs match in length, the Hankel pair
matches, every expected array is present) so a Boost update that changes them fails loudly
rather than silently.

Boost keeps ONE coefficient set per function here, unlike I and K which it tiers by digit
count. f32 therefore shares f64's coefficients and simply evaluates a longer chain than it
strictly needs. The same values are emitted at both widths so the kernel stays generic.

Source: Boost.Math's J0/J1/Y0/Y1 rational approximations (BSL-1.0).
        Struct definitions live in tables/bessel/mod.rs, hand-written.
"""

import os
import re

from mpmath import mp

mp.dps = 60

HERE = os.path.dirname(__file__)
SRC = os.path.join(HERE, "..", "..", "..", "reference", "boost-math", "include", "boost",
                   "math", "special_functions", "detail")
OUT = os.path.join(HERE, "..", "src", "tables", "bessel", "jy.rs")

BIG = re.compile(r"BOOST_MATH_BIG_CONSTANT\(\s*T\s*,\s*64\s*,\s*([^)]+?)\s*\)")
ARRAY = re.compile(r"const\s+T\s+(\w+)\[\s*\]\s*=\s*\{(.*?)\};", re.S)
SCALAR = re.compile(r"(\bx\d+)\s*=\s*static_cast<T>\(BOOST_MATH_BIG_CONSTANT\(\s*T\s*,\s*64\s*,\s*([^)]+?)\s*\)\)")

# name, header, arrays, how many small regions, region upper edges (None = J, fixed at 4 and 8)
FUNCS = [
    ("J0", "bessel_j0.hpp", ["P1", "Q1", "P2", "Q2", "PC", "QC", "PS", "QS"], 2, None),
    ("J1", "bessel_j1.hpp", ["P1", "Q1", "P2", "Q2", "PC", "QC", "PS", "QS"], 2, None),
    ("Y0", "bessel_y0.hpp", ["P1", "Q1", "P2", "Q2", "P3", "Q3", "PC", "QC", "PS", "QS"], 3, (3.0, 5.5)),
    ("Y1", "bessel_y1.hpp", ["P1", "Q1", "P2", "Q2", "PC", "QC", "PS", "QS"], 2, (4.0, 8.0)),
]


# Every sub-8 rational re-expressed in a shifted variable `t = x^2 - s`, one shift per region.
#
# This is exact algebra on the published coefficients, not a refit: the function is unchanged
# and there is no approximation risk. What changes is the conditioning of the evaluation.
# Boost evaluates in `y = x^2`, which is ill-conditioned at the top of a region: `Y_0`'s region
# 3 numerator has a Horner condition number of 13.8 near `x = 8`, and graded in a float64
# emulation the rational reads 4.92 eps there. `J_1`/`Y_1` region 2 in raw `y` is far worse
# (real Boost, compiled and graded over (4, 8]: 35.60 / 37.49 eps), because its coefficients
# reach 1.7e18. Boost's own `J_0` region 2 uses `u = 1 - x^2/64`, which is the same idea with a
# fixed shift of 64 and helps less (`J_1` region 2 in `u` still reads 12.99).
#
# Each shift minimizes the rational's worst measured error over its region (float64 Horner,
# argument `x*x - s`, graded in mpmath; the scan is in notes/rounding-sweep LOG). It is a short
# dyadic so `x*x - s` rounds once and the constant is exact at f32 too. Worst eps before ->
# after, rational alone: Y0 1.28/2.33/4.92 -> 1.13/1.05/1.20, Y1 1.90/1.87 -> 1.11/1.32,
# J0 3.65/2.80 -> 1.25/1.57, J1 2.33/12.99 -> 1.19/2.87.
SHIFTS = {
    "J0": (15.0, 49.0),
    "J1": (4.0, 37.0),
    "Y0": (6.75, 28.921875, 32.359375),
    "Y1": (0.0, 37.0),
}

# Boost's `J_0` region 2 is already in `u = 1 - y/64`, the rest in `y`.
IN_U = {("J0", 2)}


def rebase(vals, a, b):
    """Constant-first coefficients in `v` -> the same polynomial in `t`, for `v = a + b t`."""
    n = len(vals)
    out = [mp.mpf(0)] * n
    for i, c in enumerate(vals):
        c = mp.mpf(c)
        for k in range(i + 1):
            out[k] += c * mp.binomial(i, k) * a ** (i - k) * b ** k
    return out


def shift_region(arrays, tag, k):
    """Rewrite P_k/Q_k in `t = y - s`, renormalized so the top nonzero denominator coefficient is 1."""
    s = mp.mpf(SHIFTS[tag][k - 1])
    p, q = arrays[f"P{k}"], arrays[f"Q{k}"]
    if (tag, k) in IN_U:
        # u = 1 - y/64 = (1 - s/64) - t/64
        pt, qt = rebase(p, 1 - s / 64, mp.mpf(-1) / 64), rebase(q, 1 - s / 64, mp.mpf(-1) / 64)
    else:
        pt, qt = rebase(p, s, mp.mpf(1)), rebase(q, s, mp.mpf(1))
    top = [c for c in qt if c != 0][-1]
    arrays[f"P{k}"] = [mp.nstr(c / top, 20, strip_zeros=False) for c in pt]
    arrays[f"Q{k}"] = [mp.nstr(c / top, 20, strip_zeros=False) for c in qt]


WIDTH_BITS = {"f32": 24, "f64": 53}


def zero(tag, k):
    """The k-th positive zero of J_n/Y_n, from mpmath."""
    n = int(tag[1])
    return mp.besseljzero(n, k) if tag.startswith("J") else mp.besselyzero(n, k)


def lo2(tag, k, hi, lo, ty):
    """Third root word: what `hi/256 + RN(lo)` still misses of the true zero, at this width.

    `lo` is Boost's decimal, which Rust rounds to the target width; that rounding (up to half
    an ulp of `lo`, ~1e-19 in f64) is what bounds the two-word split at the zero.
    """
    root = zero(tag, k)
    a = mp.mpf(hi.strip()) / 256
    assert abs(root - a - mp.mpf(lo.strip())) < mp.mpf("1e-18"), \
        f"{tag} root {k}: Boost's split disagrees with mpmath"
    with mp.workprec(WIDTH_BITS[ty]):
        lo_rn = mp.mpf(lo.strip())
    return mp.nstr(root - a - lo_rn, 20, strip_zeros=False)


def parse(fn):
    src = open(os.path.join(SRC, fn)).read()
    arrays = {}
    for m in ARRAY.finditer(src):
        vals = BIG.findall(m.group(2))
        if vals:
            arrays[m.group(1)] = vals
    return arrays, dict(SCALAR.findall(src))


def fmt(v, suffix):
    v = v.strip()
    if not ("e" in v or "E" in v or "." in v):
        v += ".0"
    return v + suffix


def main():
    with open(OUT, "w", newline="\n") as f:
        f.write("//! Coefficient tables for the oscillatory Bessel functions `J_0`, `J_1`,\n")
        f.write("//! `Y_0` and `Y_1`.\n//!\n")
        f.write("//! GENERATED by `scripts/bessel_jy_tables.py` from Boost.Math (BSL-1.0). Do not\n")
        f.write("//! hand-edit, re-run the script. The struct definitions are hand-written in\n")
        f.write("//! [`super`] and carry the explanation of what each field is for.\n//!\n")
        f.write("//! Every array is constant-term-first. Boost keeps one set per function here\n")
        f.write("//! rather than tiering by digit count as it does for `I` and `K`, so the f32 and\n")
        f.write("//! f64 tables hold the same values and f32 simply evaluates a longer chain than\n")
        f.write("//! it needs.\n\n")
        f.write("#![allow(clippy::excessive_precision)]\n\n")
        f.write("use super::{BesselJ, BesselY};\n")

        for tag, fn, want, nregions, edges in FUNCS:
            arrays, scalars = parse(fn)
            missing = [w for w in want if w not in arrays]
            assert not missing, f"{fn}: missing {missing}"
            for name in want:
                if name.startswith("Q"):
                    p = arrays["P" + name[1:]]
                    assert len(p) == len(arrays[name]), f"{fn}: {name}/P length mismatch"
            assert len(arrays["PC"]) == len(arrays["PS"]), f"{fn}: Hankel pair length mismatch"

            # Must run AFTER the length assertions, which check Boost's own arrays.
            for k in range(1, nregions + 1):
                shift_region(arrays, tag, k)

            is_j = tag.startswith("J")
            lens = [len(arrays["P1"]), len(arrays["P2"])]
            if not is_j:
                lens.append(len(arrays["P3"]) if nregions == 3 else len(arrays["P2"]))
            lens.append(len(arrays["PC"]))

            for suffix, ty in (("f32", "f32"), ("f64", "f64")):
                sfx = "_" + suffix if False else ""
                name = f"BESSEL_{tag}_{suffix.upper()}"
                kind = "BesselJ" if is_j else "BesselY"
                f.write(f"\n/// Boost.Math `bessel_{tag.lower()}` (BSL-1.0), as `{suffix}`.\n")
                f.write(f"pub const {name}: {kind}<{ty}, {', '.join(str(n) for n in lens)}> = {kind} {{\n")

                fields = [("p1", "P1"), ("q1", "Q1"), ("p2", "P2"), ("q2", "Q2")]
                if not is_j:
                    # Y1 has two regions and repeats the second so the kernel keeps one shape.
                    third = "P3" if nregions == 3 else "P2"
                    fields += [("p3", third), ("q3", "Q" + third[1:])]
                fields += [("pc", "PC"), ("qc", "QC"), ("ps", "PS"), ("qs", "QS")]

                for field, src_name in fields:
                    f.write(f"    {field}: [\n")
                    for v in arrays[src_name]:
                        f.write(f"        {fmt(v, ty)},\n")
                    f.write("    ],\n")

                nroots = 3 if (not is_j and nregions == 3) else 2
                for k in range(1, nroots + 1):
                    f.write(f"    root{k}: {fmt(scalars[f'x{k}'], ty)},\n")
                    f.write(f"    root{k}_hi: {fmt(scalars[f'x{k}1'], ty)},\n")
                    f.write(f"    root{k}_lo: {fmt(scalars[f'x{k}2'], ty)},\n")
                    f.write(f"    root{k}_lo2: {fmt(lo2(tag, k, scalars[f'x{k}1'], scalars[f'x{k}2'], ty), ty)},\n")
                if not is_j:
                    if nregions == 2:
                        # Repeat region 2's root, and put the third threshold at region 2's
                        # own edge so it can never be selected.
                        f.write(f"    root3: {fmt(scalars['x2'], ty)},\n")
                        f.write(f"    root3_hi: {fmt(scalars['x21'], ty)},\n")
                        f.write(f"    root3_lo: {fmt(scalars['x22'], ty)},\n")
                        f.write(f"    root3_lo2: {fmt(lo2(tag, 2, scalars['x21'], scalars['x22'], ty), ty)},\n")
                    f.write(f"    threshold1: {edges[0]}{ty},\n")
                    f.write(f"    threshold2: {edges[1]}{ty},\n")
                # Y1 repeats region 2's shift for its unreachable third region.
                shifts = list(SHIFTS[tag]) + [SHIFTS[tag][-1]] * ((2 if is_j else 3) - len(SHIFTS[tag]))
                for k, s in enumerate(shifts, 1):
                    f.write(f"    shift{k}: {s}{ty},\n")
                f.write("};\n")

    print(f"wrote {os.path.normpath(OUT)}")
    for tag, fn, want, _, _ in FUNCS:
        arrays, scalars = parse(fn)
        print(f"  {tag}: " + ", ".join(f"{n}={len(arrays[n])}" for n in want))


if __name__ == "__main__":
    main()
