"""Constants for thermite-rng's `normal_fast` (src/distr.rs).

The sum `s` of four `q`-bit quarter-words of one random word is Irwin-Hall
(n = 4) over the discrete uniform on 0..m, m = 2^q - 1: mean 2m, variance
4 * ((m + 1)^2 - 1) / 12. It is placed in the mantissa of `x = 1 + s / 2^(q+2)`
(exact), so the unit-variance value is `x * SCALE - OFFSET` with

    SCALE  = 2^(q+2) / sqrt(4 * var_1)
    OFFSET = (1 + 2m / 2^(q+2)) * SCALE

    python crates/thermite-rng/scripts/distr_consts.py
"""

from mpmath import mp, mpf, sqrt

mp.dps = 50

for name, q in (("f32", 8), ("f64", 16)):
    m = 2**q - 1
    k = sqrt(mpf(3) / ((m + 1) ** 2 - 1))
    scale = k * 2 ** (q + 2)
    offset = (1 + mpf(2 * m) / 2 ** (q + 2)) * scale
    print(f"{name}: q = {q}, SCALE = {mp.nstr(scale, 25)}, OFFSET = {mp.nstr(offset, 25)}")
