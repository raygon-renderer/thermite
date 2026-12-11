"""Derive xoshiro jump polynomials (Blackman & Vigna, "Scrambled Linear
Pseudorandom Number Generators", 2021) for thermite-rng.

The state update is linear over GF(2). A jump of J steps is the polynomial
x^J mod p(x), p the minimal polynomial of the transition, applied as
sum_n c_n M^n s, which is the reference implementations' jump loop: for each
set bit n (word n // W, bit n % W) xor the current state into an accumulator,
then step. Bit n of the emitted words is c_n.

p comes from Berlekamp-Massey on one state bit. The method is checked on
small J against direct stepping before printing the 2^k constants.

    python crates/thermite-rng/scripts/xoshiro_jump.py
"""

import random


def rotl(x, k, w):
    m = (1 << w) - 1
    return ((x << k) | (x >> (w - k))) & m


def step(s, w, a, b):
    """xoshiro state transition (shared by ++, **, +); a = shift, b = rotate."""
    m = (1 << w) - 1
    s0, s1, s2, s3 = s
    t = (s1 << a) & m
    s2 ^= s0
    s3 ^= s1
    s1 ^= s2
    s0 ^= s3
    s2 ^= t
    s3 = rotl(s3, b, w)
    return [s0, s1, s2, s3]


def berlekamp_massey(bits):
    """Minimal connection polynomial over GF(2), as an int (bit i = x^i)."""
    c, b = 1, 1
    l, m = 0, 1
    for n in range(len(bits)):
        d = bits[n]
        for i in range(1, l + 1):
            d ^= ((c >> i) & 1) & bits[n - i]
        if d == 0:
            m += 1
        elif 2 * l <= n:
            t = c
            c ^= b << m
            l = n + 1 - l
            b, m = t, 1
        else:
            c ^= b << m
            m += 1
    # Connection poly C(x) = 1 + c_1 x + ... + c_L x^L; characteristic = reciprocal.
    return int(format(c, "b").zfill(l + 1)[::-1], 2) if c.bit_length() <= l + 1 else None, l


def pmulmod(a, b, p):
    deg = p.bit_length() - 1
    r = 0
    while b:
        if b & 1:
            r ^= a
        b >>= 1
        a <<= 1
        if (a >> deg) & 1:
            a ^= p
    return r


def xpow(e, p):
    """x^e mod p over GF(2)."""
    r, base = 1, 2
    while e:
        if e & 1:
            r = pmulmod(r, base, p)
        base = pmulmod(base, base, p)
        e >>= 1
    return r


def apply_poly(c, s, w, a, b, n):
    acc = [0, 0, 0, 0]
    for i in range(n):
        if (c >> i) & 1:
            acc = [x ^ y for x, y in zip(acc, s)]
        s = step(s, w, a, b)
    return acc


def derive(name, w, a, b, jumps):
    n = 4 * w
    rng = random.Random(1)
    s = [rng.getrandbits(w) for _ in range(4)]
    seq, t = [], s
    for _ in range(2 * n + 16):
        seq.append(t[0] & 1)
        t = step(t, w, a, b)
    p, l = berlekamp_massey(seq)
    assert l == n, f"{name}: minimal polynomial degree {l}, expected {n}"
    assert p >> n == 1

    # Method check: x^J mod p vs J direct steps, several J and states.
    for j in (1, 2, 3, 1000, 12345, 70001):
        q = xpow(j, p)
        for _ in range(3):
            s0 = [rng.getrandbits(w) for _ in range(4)]
            d = s0
            for _ in range(j):
                d = step(d, w, a, b)
            assert apply_poly(q, s0, w, a, b, n) == d, f"{name}: jump {j} mismatch"

    for label, e in jumps:
        q = xpow(1 << e, p)
        words = [(q >> (w * i)) & ((1 << w) - 1) for i in range(4)]
        hexw = 16 if w == 64 else 8
        print(f"{name} {label} (2^{e}): " + ", ".join(f"0x{x:0{hexw}x}" for x in words))


if __name__ == "__main__":
    derive("xoshiro256", 64, 17, 45, [("JUMP", 128), ("LONG_JUMP", 192)])
    derive("xoshiro128", 32, 9, 11, [("JUMP", 64), ("LONG_JUMP", 96)])
