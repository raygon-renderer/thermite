"""
Single source of truth for every mathematical constant in the workspace.

    python gen_consts.py            # regenerate all six files
    python gen_consts.py --check    # exit 1 if anything is stale (CI)

Generates, in full:

    crates/thermite/src/math/consts/mod.rs          FloatConsts, f32/f64/Vector impls
    crates/thermite-compensated/src/consts/mod.rs   double-double splits + log tables
    crates/thermite-interval/src/consts/mod.rs      BoundedFloatConsts wiring
    crates/thermite-interval/src/consts_table.rs    exact enclosure pairs
    crates/thermite-special/src/tables/bernoulli.rs        BernoulliNumbers, f32/f64 tables
    crates/thermite-compensated/src/consts/bernoulli.rs    the same tables, double-double
    crates/thermite-curves/src/window/coeffs.rs            cosine-sum window tables
    crates/thermite-quadrature/src/tables/
        gauss_legendre.rs   Gauss-Legendre half-rules
        tanh_sinh.rs        tanh-sinh nodes, levels 0-6
        exp_sinh.rs         exp-sinh nodes, levels 0-6
        sinh_sinh.rs        sinh-sinh nodes, levels 0-6
        gauss_kronrod.rs    Gauss-Kronrod half-rules
        patterson.rs        Gauss-Kronrod-Patterson nested rules

The reusable machinery each of those needs lives in a hand-written `macros.rs`
beside it and is never touched here. Adding a constant is therefore one edit:
append it to `CONSTS` below and re-run this script. Nothing else in the
workspace lists constant names. Every other site goes through the
`for_each_float_const!` / `for_each_math_const!` callback macros emitted into
thermite's `consts/mod.rs`.

Numerics: every value is computed from its mathematical definition with mpmath
at 80 significant digits, then converted with EXACT rational arithmetic
(`fractions.Fraction`), so nothing rounds twice.

  * thermite gets a 40-digit decimal literal, which rounds correctly to nearest
    in both f32 and f64 (Rust parses float literals with correct rounding),
  * thermite-compensated gets `(RN(c), RN(c - RN(c)))` in the target format, as
    hex, so the split is unambiguous,
  * thermite-interval gets the two consecutive floats bracketing the true value,
    decided by exact rational comparison, degenerate when representable.

thermite-interval's `consts` test binary is the check on all of it: it audits
every constant for correct rounding and cross-checks the three representations
against each other.
"""

import os
import struct
import sys
from fractions import Fraction

import mpmath as mp

mp.mp.dps = 80

ROOT = os.path.dirname(os.path.abspath(__file__))

pi = +mp.pi
e = +mp.e
euler = +mp.euler
phi = (1 + mp.sqrt(5)) / 2
plastic = mp.findroot(lambda x: x**3 - x - 1, mp.mpf("1.3247"))


def reciprocal_fibonacci():
    """Sum of 1/F(k), k >= 1. Terms fall off like phi^-k, so 400 of them are
    far below the 80-digit working precision."""
    return mp.fsum(1 / mp.fib(k) for k in range(1, 401))


def laplace_limit():
    """Root of x*exp(sqrt(1+x^2)) / (1 + sqrt(1+x^2)) = 1."""
    f = lambda x: x * mp.exp(mp.sqrt(1 + x**2)) / (1 + mp.sqrt(1 + x**2)) - 1
    return mp.findroot(f, mp.mpf("0.6627434193"))


def erdos_borwein():
    """Sum of 1/(2^k - 1), k >= 1. Geometric, so 400 terms is far past 80 digits."""
    return mp.fsum(1 / (mp.mpf(2) ** k - 1) for k in range(1, 401))


def niven():
    """1 + sum of (1 - 1/zeta(k)), k >= 2. Terms fall off like 2^-k."""
    return 1 + mp.fsum(1 - 1 / mp.zeta(k) for k in range(2, 401))


def fransen_robinson():
    """Integral of 1/Gamma(x) over (0, inf). Split at the peak and out along the
    super-exponential tail; the node list is redundant enough that halving the
    spacing does not move a single one of the 80 digits."""
    return mp.quad(lambda x: 1 / mp.gamma(x), [0, 1, 2, 3, 5, 10, 20, 50, mp.inf])


def golomb_dickman():
    """lambda = integral of exp(li(t)) over (0, 1)."""
    return mp.quad(lambda t: mp.exp(mp.li(t)), [0, mp.mpf("0.5"), 1])


def artin(small_primes=100, terms=60):
    """A = prod_p (1 - 1/(p(p-1))), over ALL primes.

    The bare product converges like 1/p, so the tail is reached through the prime
    zeta function instead: 1/(p(p-1)) = sum_{j>=2} p^-j, hence

        log(1 - u) = -sum_{m>=1} u^m/m,   u^m = sum_{i>=0} C(m+i-1, i) p^-(2m+i)

    and collecting by exponent s = 2m+i turns the p-sum into P(s), which mpmath
    provides directly. Primes below `small_primes` are multiplied in exactly and
    subtracted out of each P(s): expanding them would need s in the thousands,
    because C(m+i-1, i) grows far faster than 2^-s shrinks. With the head taken
    exactly, u <= 1e-4 and 60 terms already agree past 40 digits."""
    small = list(mp.libmp.libintmath.list_primes(small_primes))
    head = mp.mpf(1)
    for p in small:
        head *= 1 - mp.mpf(1) / (p * (p - 1))
    log_tail = mp.mpf(0)
    for s in range(2, terms + 1):
        c = mp.fsum(mp.binomial(m + (s - 2 * m) - 1, s - 2 * m) / m for m in range(1, s // 2 + 1))
        log_tail -= c * (mp.primezeta(s) - mp.fsum(mp.mpf(p) ** -s for p in small))
    return head * mp.exp(log_tail)


# Defined by the Feigenbaum functional equation, which mpmath does not solve.
# OEIS A006890, digits transcribed.
FEIGENBAUM_DELTA = mp.mpf(
    "4.6692016091029906718532038204662016172581855774757686327456513430041343302113147371386897440239480138171659848551898"
)

# Marker for the constants whose value depends on the format's precision.
# `EPS[name](p)` takes the mantissa bit count of the REPRESENTATION: 24/53 for
# a plain f32/f64, and 47/105 for a double-double built out of them.
NINE_LN_9 = 9 * mp.log(9)


def _nine_ln_9_lo(p):
    # The residual of the base format's rounding of 9 ln 9 (f32 for p <= 47).
    nearest = nearest_f32 if p <= 47 else nearest_f64
    r = exact(NINE_LN_9) - Fraction(nearest(exact(NINE_LN_9)))
    return mp.mpf(r.numerator) / mp.mpf(r.denominator)


EPS = {
    "EPSILON": lambda p: mp.mpf(2) ** -(p - 1),
    "SQRT_EPSILON": lambda p: mp.sqrt(mp.mpf(2) ** -(p - 1)),
    "FOURTH_ROOT_EPSILON": lambda p: mp.sqrt(mp.sqrt(mp.mpf(2) ** -(p - 1))),
    "NINE_LN_9_LO": _nine_ln_9_lo,
}

# ---------------------------------------------------------------------------
# THE CONSTANTS. (name, value, doc). `None` as the value marks an EPS entry.
# Order here is the order everywhere: trait declaration, macro expansion, tables.
# ---------------------------------------------------------------------------

CONSTS = [
    ("NEG_ZERO", mp.mpf("-0"), "Negative zero (-0) (only sign bit set)"),
    ("E", e, "Euler's number (e)"),
    ("EULER_GAMMA", euler, "Euler-Mascheroni constant (γ)"),
    ("PI_SQUARED", pi**2, r"`$\pi^2$`"),
    ("PI_CUBED", pi**3, r"`$\pi^3$`"),
    ("PI_FOURTH", pi**4, r"`$\pi^4$`"),
    ("FRAC_1_PI", 1 / pi, r"`$1/\pi$`"),
    ("FRAC_1_SQRT_2", 1 / mp.sqrt(2), r"`$1/\sqrt{2}$`"),
    ("FRAC_1_SQRT_3", 1 / mp.sqrt(3), r"`$1/\sqrt{3}$`"),
    ("FRAC_1_SQRT_5", 1 / mp.sqrt(5), r"`$1/\sqrt{5}$`"),
    ("FRAC_2_PI", 2 / pi, r"`$2/\pi$`"),
    ("FRAC_1_SQRT_PI", 1 / mp.sqrt(pi), r"`$1/\sqrt{\pi}$`"),
    ("FRAC_1_SQRT_SQRT_PI", 1 / mp.sqrt(mp.sqrt(pi)), r"`$\pi^{-1/4}$`, the normalization of the Hermite functions"),
    ("FRAC_2_SQRT_PI", 2 / mp.sqrt(pi), r"`$2/\sqrt{\pi}$`"),
    ("FRAC_SQRT_PI_2", mp.sqrt(pi) / 2, r"`$\sqrt{\pi}/2$`"),
    ("FRAC_1_SQRT_TAU", 1 / mp.sqrt(2 * pi), r"`$1/\sqrt{2\pi}$`"),
    ("FRAC_PI_2", pi / 2, r"`$\pi/2$`"),
    ("FRAC_PI_3", pi / 3, r"`$\pi/3$`"),
    ("FRAC_PI_4", pi / 4, r"`$\pi/4$`"),
    ("FRAC_PI_6", pi / 6, r"`$\pi/6$`"),
    ("FRAC_PI_8", pi / 8, r"`$\pi/8$`"),
    ("FRAC_PI_180", pi / 180, r"`$\pi/180$`"),
    ("FRAC_180_PI", 180 / pi, r"`$180/\pi$`"),
    ("LN_2", mp.log(2), r"`$\ln 2$`"),
    ("LN_10", mp.log(10), r"`$\ln 10$`"),
    ("LN_PI", mp.log(pi), r"`$\ln \pi$`"),
    ("LN_TAU", mp.log(2 * pi), r"`$\ln 2\pi$`"),
    ("LN_9", mp.log(9), r"`$\ln 9$`"),
    (
        "NINE_LN_9_HI",
        NINE_LN_9,
        r"""`$9 \ln 9$`, the high word of the two-word split used by the Stirling shift in
`thermite-special`'s Poisson kernel. `$9 \ln 9 \approx 19.8$` sits in an exponent, where
one rounding of it is about 8 ulp of the density.""",
    ),
    (
        "NINE_LN_9_LO",
        None,
        r"`$9 \ln 9$` minus [`NINE_LN_9_HI`](Self::NINE_LN_9_HI), exactly. Format-dependent like the epsilons.",
    ),
    ("FRAC_LN_PI_2", mp.log(pi) / 2, r"`$\frac{1}{2}\ln \pi$`"),
    (
        "FRAC_LN_TAU_2",
        mp.log(2 * pi) / 2,
        r"`$\frac{1}{2}\ln 2\pi$`, the constant term of the Stirling series for `$\ln \Gamma$`",
    ),
    ("LOG2_10", mp.log(10, 2), r"`$\log_2 10$`"),
    ("LOG2_E", mp.log(e, 2), r"`$\log_2 e$`"),
    ("LOG2_PI", mp.log(pi, 2), r"`$\log_2 \pi$`"),
    ("LOG10_2", mp.log(2, 10), r"`$\log_{10} 2$`"),
    ("LOG10_E", mp.log(e, 10), r"`$\log_{10} e$`"),
    ("PI", pi, "Archimedes' constant (π)"),
    ("SQRT_2", mp.sqrt(2), r"`$\sqrt{2}$`"),
    ("SQRT_3", mp.sqrt(3), r"`$\sqrt{3}$`"),
    ("SQRT_5", mp.sqrt(5), r"`$\sqrt{5}$`"),
    ("SQRT_E", mp.sqrt(e), r"`$\sqrt{e}$`"),
    ("EPSILON", None, "The machine epsilon"),
    ("SQRT_EPSILON", None, r"The square root of the machine epsilon (`$\sqrt{\varepsilon}$`)"),
    ("FOURTH_ROOT_EPSILON", None, r"The fourth root of the machine epsilon (`$\sqrt[4]{\varepsilon}$`)"),
    ("TAU", 2 * pi, "The full circle constant (τ)"),
    ("SQRT_FRAC_PI_2", mp.sqrt(pi / 2), r"`$\sqrt{\pi/2}$`"),
    ("SQRT_TAU", mp.sqrt(2 * pi), r"`$\sqrt{2\pi}$`"),
    ("PHI", phi, "The golden ratio (φ)"),
    ("FRAC_1_PHI", 1 / phi, r"`$1/\varphi = \varphi - 1$`, the 1D golden-ratio low-discrepancy increment"),
    ("FRAC_1_PHI_SQUARED", 1 / phi**2, r"`$1/\varphi^2$`"),
    (
        "GOLDEN_ANGLE",
        2 * pi / phi**2,
        r"""The golden angle `$2\pi/\varphi^2 = \pi(3 - \sqrt{5})$` in radians

The rotation between successive samples in a Vogel (sunflower) disk spiral.""",
    ),
    ("FRAC_1_3", mp.mpf(1) / 3, r"`$1/3$`"),
    ("FRAC_2_3", mp.mpf(2) / 3, r"`$2/3$`"),
    ("FRAC_1_4", mp.mpf(1) / 4, r"`$1/4$`"),
    ("FRAC_1_6", mp.mpf(1) / 6, r"`$1/6$`"),
    ("FRAC_1_E", 1 / e, r"`$1/e$`"),
    ("FRAC_NEG_1_E", -1 / e, r"`$-1/e$`"),
    ("FRAC_1_2", mp.mpf(1) / 2, r"`$1/2$`"),
    ("FRAC_3_4", mp.mpf(3) / 4, r"`$3/4$`"),
    ("LN_LN_2", mp.log(mp.log(2)), r"`$\ln(\ln 2)$`, the median of the Gumbel distribution"),
    ("SQRT_LN_4", mp.sqrt(mp.log(4)), r"`$\sqrt{\ln 4}$`"),
    ("FRAC_2PI_3", 2 * pi / 3, r"`$2\pi/3$`"),
    ("FRAC_3PI_4", 3 * pi / 4, r"`$3\pi/4$`"),
    ("FRAC_4PI_3", 4 * pi / 3, r"`$4\pi/3$`, the volume of the unit sphere"),
    ("FOUR_PI", 4 * pi, r"`$4\pi$`, the solid angle of the whole sphere in steradians"),
    ("FRAC_1_4PI", 1 / (4 * pi), r"`$1/(4\pi)$`, the density of the uniform distribution on the sphere"),
    ("FRAC_1_TAU", 1 / (2 * pi), r"`$1/(2\pi)$`"),
    ("SQRT_PI", mp.sqrt(pi), r"`$\sqrt{\pi}$`"),
    ("PI_MINUS_3", pi - 3, r"`$\pi - 3$`"),
    ("FOUR_MINUS_PI", 4 - pi, r"`$4 - \pi$`"),
    ("PI_POW_E", pi**e, r"`$\pi^e$`"),
    ("CBRT_2", mp.cbrt(2), r"`$\sqrt[3]{2}$`"),
    ("CBRT_3", mp.cbrt(3), r"`$\sqrt[3]{3}$`"),
    ("CBRT_PI", mp.cbrt(pi), r"`$\sqrt[3]{\pi}$`"),
    ("FRAC_1_CBRT_PI", 1 / mp.cbrt(pi), r"`$1/\sqrt[3]{\pi}$`"),
    ("FRAC_1_SQRT_E", 1 / mp.sqrt(e), r"`$1/\sqrt{e} = e^{-1/2}$`"),
    ("E_POW_PI", e**pi, r"`$e^\pi$`, Gelfond's constant"),
    (
        "GELFOND_SCHNEIDER",
        mp.mpf(2) ** mp.sqrt(2),
        r"`$2^{\sqrt{2}}$`, the Gelfond-Schneider constant (also called Hilbert's number)",
    ),
    ("SIN_1", mp.sin(1), r"`$\sin 1$`"),
    ("COS_1", mp.cos(1), r"`$\cos 1$`"),
    ("TAN_1", mp.tan(1), r"`$\tan 1$`"),
    ("SINH_1", mp.sinh(1), r"`$\sinh 1$`"),
    ("COSH_1", mp.cosh(1), r"`$\cosh 1$`"),
    ("TANH_1", mp.tanh(1), r"`$\tanh 1$`"),
    ("LN_PHI", mp.log(phi), r"`$\ln \varphi$`"),
    ("FRAC_1_LN_PHI", 1 / mp.log(phi), r"`$1/\ln \varphi$`"),
    ("FRAC_1_EULER_GAMMA", 1 / euler, r"`$1/\gamma$`"),
    ("EULER_GAMMA_SQUARED", euler**2, r"`$\gamma^2$`"),
    ("ZETA_2", mp.zeta(2), r"`$\zeta(2) = \pi^2/6$`"),
    ("ZETA_3", mp.zeta(3), r"`$\zeta(3)$`, Apery's constant"),
    ("ZETA_4", mp.zeta(4), r"`$\zeta(4) = \pi^4/90$`"),
    ("CATALAN", +mp.catalan, r"Catalan's constant `$K$`"),
    ("GLAISHER", +mp.glaisher, r"The Glaisher-Kinkelin constant `$A$`"),
    ("KHINCHIN", +mp.khinchin, r"Khinchin's constant `$K_0$`"),
    (
        "LEVY",
        mp.exp(pi**2 / (12 * mp.log(2))),
        r"""Levy's constant `$e^{\pi^2/(12\ln 2)}$`

The limit of `$q_n^{1/n}$` for the denominators of almost every real number's
continued fraction expansion, the companion to [`KHINCHIN`].

[`KHINCHIN`]: FloatConsts::KHINCHIN""",
    ),
    (
        "EXTREME_VALUE_SKEWNESS",
        12 * mp.sqrt(6) * mp.zeta(3) / pi**3,
        r"`$12\sqrt{6}\,\zeta(3)/\pi^3$`, the skewness of the extreme value distribution",
    ),
    (
        "RAYLEIGH_SKEWNESS",
        2 * mp.sqrt(pi) * (pi - 3) / (4 - pi) ** mp.mpf("1.5"),
        r"`$2\sqrt{\pi}(\pi-3)/(4-\pi)^{3/2}$`, the skewness of the Rayleigh distribution",
    ),
    (
        "RAYLEIGH_KURTOSIS_EXCESS",
        -(6 * pi**2 - 24 * pi + 16) / (4 - pi) ** 2,
        r"`$-(6\pi^2 - 24\pi + 16)/(4-\pi)^2$`, the excess kurtosis of the Rayleigh distribution",
    ),
    (
        "RAYLEIGH_KURTOSIS",
        3 - (6 * pi**2 - 24 * pi + 16) / (4 - pi) ** 2,
        r"""`$3 - (6\pi^2 - 24\pi + 16)/(4-\pi)^2$`, the kurtosis of the Rayleigh distribution

Boost's constants table prints this formula with the opposite sign, but lists the
(correct) value 3.245089. Kurtosis is `3 + `[`RAYLEIGH_KURTOSIS_EXCESS`].

[`RAYLEIGH_KURTOSIS_EXCESS`]: FloatConsts::RAYLEIGH_KURTOSIS_EXCESS""",
    ),
    ("FEIGENBAUM_DELTA", FEIGENBAUM_DELTA, r"The first Feigenbaum constant `$\delta$`"),
    (
        "PLASTIC_RATIO",
        plastic,
        r"The plastic ratio `$\rho$`, the real root of `$x^3 = x + 1$`",
    ),
    (
        "FRAC_1_PLASTIC_RATIO",
        1 / plastic,
        r"""`$1/\rho$`, the first increment of the 2D R2 low-discrepancy sequence

The plastic ratio is to two dimensions what `$\varphi$` is to one: the pair
`$(1/\rho, 1/\rho^2)$` generates the additive-recurrence R2 sequence.""",
    ),
    ("FRAC_1_PLASTIC_RATIO_SQUARED", 1 / plastic**2, r"`$1/\rho^2$`, the second R2 increment"),
    ("GAUSS", 1 / mp.agm(1, mp.sqrt(2)), r"Gauss's constant `$G = 1/\mathrm{agm}(1, \sqrt{2})$`"),
    (
        "LEMNISCATE",
        pi / mp.agm(1, mp.sqrt(2)),
        r"The lemniscate constant `$\varpi = \pi G = 2\int_0^1 dt/\sqrt{1-t^4}$`",
    ),
    ("DOTTIE", mp.findroot(lambda x: mp.cos(x) - x, mp.mpf("0.739")), r"The Dottie number, the unique real solution of `$\cos x = x$`"),
    (
        "OMEGA",
        mp.findroot(lambda x: x * mp.exp(x) - 1, mp.mpf("0.5671")),
        r"The omega constant `$\Omega$`, the solution of `$\Omega e^{\Omega} = 1$`, i.e. `$W(1)$`",
    ),
    (
        "PSI",
        reciprocal_fibonacci(),
        r"The reciprocal Fibonacci constant `$\psi = \sum_{k=1}^{\infty} 1/F_k$`",
    ),
    ("LAPLACE_LIMIT", laplace_limit(), r"The Laplace limit, the root of `$x e^{\sqrt{1+x^2}} / (1 + \sqrt{1+x^2}) = 1$`"),
    (
        "ERDOS_BORWEIN",
        erdos_borwein(),
        r"The Erdos-Borwein constant `$E = \sum_{k=1}^{\infty} 1/(2^k - 1)$`",
    ),
    (
        "NIVEN",
        niven(),
        r"Niven's constant `$1 + \sum_{k=2}^{\infty} (1 - 1/\zeta(k))$`, the average maximum prime exponent",
    ),
    (
        "SOLDNER",
        mp.findroot(mp.li, mp.mpf("1.4513")),
        r"The Ramanujan-Soldner constant `$\mu$`, the positive root of the logarithmic integral `$\mathrm{li}(x)$`",
    ),
    (
        "FRANSEN_ROBINSON",
        fransen_robinson(),
        r"The Fransen-Robinson constant `$\int_0^{\infty} dx/\Gamma(x)$`",
    ),
    (
        "GOLOMB_DICKMAN",
        golomb_dickman(),
        r"The Golomb-Dickman constant `$\lambda = \int_0^1 e^{\mathrm{li}(t)}\,dt$`",
    ),
    (
        "TWIN_PRIME",
        +mp.twinprime,
        r"The twin prime constant `$C_2 = \prod_{p \ge 3} (1 - 1/(p-1)^2)$`",
    ),
    (
        "MERTENS",
        +mp.mertens,
        r"The Meissel-Mertens constant `$M = \gamma + \sum_p (\ln(1 - 1/p) + 1/p)$`",
    ),
    (
        "ARTIN",
        artin(),
        r"""Artin's constant `$A = \prod_p (1 - 1/(p(p-1)))$`

The conjectured density of primes admitting a given non-square integer > 1 as a
primitive root.""",
    ),
]

NAMES = [c[0] for c in CONSTS]
# Names whose value is the same in every format, i.e. everything but the epsilons.
MATH_NAMES = [c[0] for c in CONSTS if c[1] is not None]

# thermite-compensated's reciprocal-log table: 1/ln(b) for b = 3..32, used to
# turn a natural log into log-base-b with one multiply.
LOG_TABLE_BASES = range(3, 33)

# Cody-Waite pieces for exp's argument reduction. HAND-TUNED, not "ln 2 to more
# digits" (see the comment emitted beside them). Deliberately narrow so that
# `k * piece` is exact for the whole exponent range, which is what buys the
# reduction its accuracy. Do not "improve" these by widening them.
LN_2_EXTENDED = {
    "f32": ["0x1.62e4000000000p-1", "0x1.7f7e000000000p-20", "-0x1.c610ca0000000p-37"],
    "f64": ["0x1.62e42fefa3800p-1", "0x1.ef35793c76800p-45", "-0x1.9ff0342542fc3p-90"],
}

LN_2_EXTENDED_DOC = {
    "f32": """// LN_2_EXTENDED: Cody-Waite pieces, NOT simply ln(2) to ever more digits.
//
// `exp_internal` reduces with `r -= k * LN_2_EXTENDED[i]`, where both `k` and the piece
// are plain (uncompensated) vectors, so each product is a single rounded multiply. The
// pieces therefore have to be narrow enough that those products are exact, which is
// what buys the reduction its accuracy. The compensated subtraction around them is
// already exact on its own.
//
// f32 carries 24 mantissa bits and `exp` overflows near 88.7, so |k| <= 128 needs 8 of
// them: the leading pieces get 24 - 8 = 16 bits each and the tail takes the remainder.
// Verified exact for |k| <= 160. Worst-case reduction error 5.2e-17, against the ~3.6e-15
// that double-single needs.
//
// Widening these to "more accurate" full-precision values silently makes `exp` WORSE.
// At ~21 bits per piece the product is inexact past about k = 16.""",
    "f64": """// LN_2_EXTENDED: Cody-Waite pieces. See the f32 table above for why these are narrow.
//
// f64 carries 53 mantissa bits and `exp` overflows near 709.8, so |k| <= 1024 needs 11
// of them: 53 - 11 = 42 bits per leading piece, tail takes the remainder. Verified exact
// for |k| <= 1100. Worst-case reduction error 2.9e-42, against the ~1.2e-32 that
// double-double needs.
//
// Full-precision f64 values here make every `k * piece` a rounded multiply and cap `exp`
// at about 50 bits (1.1e-15 relative at x = 29, growing with |k|). `ln` inherits that
// ceiling through its Halley step, and everything built on the pair (`powf`, the gamma
// family) inherits it in turn.""",
}


# --- exact conversions -------------------------------------------------------


def exact(x):
    """mpmath value -> exact Fraction (an mpf is a dyadic rational, so lossless)."""
    x = mp.mpf(x)
    if x == 0:
        return Fraction(0)
    from mpmath.libmp import to_rational

    return Fraction(*to_rational(x._mpf_))


def f64_bits(v):
    return struct.unpack("<Q", struct.pack("<d", v))[0]


def f32_bits(v):
    return struct.unpack("<I", struct.pack("<f", v))[0]


def f32_from_bits(b):
    return struct.unpack("<f", struct.pack("<I", b))[0]


def f32_next(v, up):
    b = f32_bits(v)
    if v == 0.0:
        return f32_from_bits(1 if up else 0x80000001)
    neg = b >> 31
    b += 1 if ((up and not neg) or (not up and neg)) else -1
    return f32_from_bits(b)


def f64_next(v, up):
    import math

    return math.nextafter(v, math.inf if up else -math.inf)


def nearest_f64(true):
    # float(Fraction) is correctly rounded (half-even) in CPython.
    return float(true)


def nearest_f32(true):
    # A cast through f64 can double-round by at most one ulp, so fix by exact search.
    c = struct.unpack("<f", struct.pack("<f", float(true)))[0]
    cands = [f32_next(c, False), c, f32_next(c, True)]
    return min(cands, key=lambda v: (abs(Fraction(v) - true), f32_bits(v) & 1))


FMT = {
    # name: (mantissa bits, nearest, next, bits, bit width)
    "f32": (24, nearest_f32, f32_next, f32_bits, 8),
    "f64": (53, nearest_f64, f64_next, f64_bits, 16),
}


def value(name, val, mantissa_bits):
    """The true value of `name` in a format with `mantissa_bits` of precision."""
    return EPS[name](mantissa_bits) if val is None else val


def split(true, nearest):
    """Double-double split: (hi, lo) with hi = RN(c), lo = RN(c - hi)."""
    hi = nearest(true)
    lo = nearest(true - Fraction(hi))
    return hi, lo


def bracket(true, fmt):
    """The two consecutive floats enclosing `true`; equal when representable."""
    _, nearest, step, _, _ = FMT[fmt]
    c = nearest(true)
    fc = Fraction(c)
    if fc == true:
        return c, c
    lo, hi = (c, step(c, True)) if fc < true else (step(c, False), c)
    assert Fraction(lo) < true < Fraction(hi), "bracket does not enclose"
    assert step(lo, True) == hi, "bracket is not one ulp wide"
    return lo, hi


def bits_lit(v, fmt):
    _, _, _, bits, width = FMT[fmt]
    return f"{fmt}::from_bits(0x{bits(v):0{width}X})"


def decimal(v):
    """40 significant digits: rounds correctly into both f32 and f64."""
    return mp.nstr(v, 40, strip_zeros=False)


# --- shared emission helpers -------------------------------------------------

GENERATED = "// @generated by gen_consts.py at the workspace root. DO NOT EDIT BY HAND."


def doc_lines(doc, indent):
    return "\n".join(f"{indent}///{' ' + line if line else ''}" for line in doc.split("\n"))


# --- 1. thermite: crates/thermite/src/math/consts/mod.rs ---------------------


def gen_thermite():
    w = []
    p = w.append
    p(GENERATED)
    p("//")
    p("// Add or change a constant in `CONSTS` in that script and re-run it. The reusable")
    p("// `impl_consts!` machinery lives in `macros.rs` beside this file and is hand-written.")
    p("//")
    p("// The literals ARE the constants, at full precision, so `approx_constant` (which wants")
    p("// `core::f64::consts::PI` written instead) and `excessive_precision` are both noise here.")
    p("#![allow(clippy::approx_constant, clippy::excessive_precision)]")
    p("")
    p("#[macro_use]")
    p("mod macros;")
    p("")
    p("use crate::vector::{SplatConst, SplatVector, VectorValue};")
    p("use crate::{Vector, register::FloatRegister};")
    p("")
    p("/// Extensive set of constant special values used in float operations.")
    p("pub trait FloatConsts {")
    for i, (name, _, doc) in enumerate(CONSTS):
        if i:
            p("")
        p(doc_lines(doc, "    "))
        p(f"    const {name}: Self;")
    p("}")
    p("")
    p("/// Expands `$mac!` with the name of every [`FloatConsts`] constant, in declaration")
    p("/// order, so no other crate ever has to keep a list of them in sync.")
    p("///")
    p("/// Tokens after the macro name are passed through ahead of the names, which is how a")
    p("/// callback takes arguments of its own:")
    p("///")
    p("/// ```ignore")
    p("/// thermite::for_each_float_const!(check_consts, V, E;);  // check_consts!(V, E; PI, TAU, ...)")
    p("/// ```")
    p("#[macro_export]")
    p("#[doc(hidden)]")
    p("macro_rules! for_each_float_const {")
    p("    ($mac:ident $(, $($pre:tt)*)?) => {")
    p("        $mac!($($($pre)*)? " + ", ".join(NAMES) + ");")
    p("    };")
    p("}")
    p("")
    p("/// Like [`for_each_float_const!`], minus the constants whose value depends on the")
    p("/// representation's precision (`EPSILON`, `SQRT_EPSILON`, `FOURTH_ROOT_EPSILON`,")
    p("/// `NINE_LN_9_LO`).")
    p("///")
    p("/// Use this for anything that compares one representation's constants against")
    p("/// another's: a `Compensated<f64>` carries its own, much smaller, epsilon.")
    p("#[macro_export]")
    p("#[doc(hidden)]")
    p("macro_rules! for_each_math_const {")
    p("    ($mac:ident $(, $($pre:tt)*)?) => {")
    p("        $mac!($($($pre)*)? " + ", ".join(MATH_NAMES) + ");")
    p("    };")
    p("}")
    p("")
    p("")
    p("crate::for_each_float_const!(impl_consts);")
    for fmt in ("f32", "f64"):
        mant = FMT[fmt][0]
        p("")
        p("impl_consts! {@")
        p(f"    {fmt} {{")
        for name, val, _ in CONSTS:
            if name == "NEG_ZERO":
                p(f"        NEG_ZERO = -0.0{fmt},")
            else:
                p(f"        {name} = {decimal(value(name, val, mant))},")
        p("    }")
        p("}")
    p("")
    return "\n".join(w)


# --- 2. thermite-compensated: crates/thermite-compensated/src/consts/mod.rs --


def gen_compensated():
    w = []
    p = w.append
    p(GENERATED)
    p("//")
    p("// Double-double `(value, error)` splits of every `FloatConsts` constant, plus the")
    p("// reciprocal-log table `log_base` reduces through. The carrier/macro machinery is")
    p("// hand-written in `macros.rs` beside this file.")
    p("#![allow(clippy::approx_constant)]")
    p("")
    p("#[macro_use]")
    p("mod macros;")
    p("#[cfg(feature = \"special\")]")
    p("mod bernoulli;")
    p("")
    p("use core::marker::PhantomData;")
    p("")
    p("use thermite::{")
    p("    Vector,")
    p("    math::FloatConsts,")
    p("    vector::{SplatConst, const_splat},")
    p("};")
    p("")
    p("use super::{Compensated, ScalarValue};")
    p("")
    p("use self::macros::{Ln2Extended, LogTableError, LogTableValue};")
    p("")
    p(f"pub const LOG_TABLE_SIZE: usize = {len(LOG_TABLE_BASES)};")
    p("")
    p("/// Helper trait to store precomputed compensated logarithm table for small integer bases.")
    p("pub trait CompensatedLogTable<T = Self>: FloatConsts {")
    p(f"    /// The log table entries for bases {LOG_TABLE_BASES[0]}..={LOG_TABLE_BASES[-1]} as (high, low) pairs.")
    p("    const LOG_TABLE: [Compensated<T>; LOG_TABLE_SIZE];")
    p("")
    p("    /// Third part of extended precision ln(2), where the first two parts are provided by `LN_2`.")
    p("    const LN_2_EXTENDED: [T; 3];")
    p("}")
    p("")
    p("impl<R: thermite::register::FloatRegister> CompensatedLogTable<Self> for Vector<R>")
    p("where")
    p("    R::Element: CompensatedLogTable<R::Element>,")
    p("{")
    p("    #[rustfmt::skip]")
    p("    const LOG_TABLE: [Compensated<Self>; LOG_TABLE_SIZE] = log_table!(")
    for row in range(0, len(LOG_TABLE_BASES), 10):
        idx = range(row, min(row + 10, len(LOG_TABLE_BASES)))
        p("        " + " ".join(f"{i:2}," for i in idx))
    p("    );")
    p("")
    p("    const LN_2_EXTENDED: [Self; 3] = [")
    for i in range(3):
        p(f"        const_splat::<Self, Ln2Extended<R::Element, {i}>>(),")
    p("    ];")
    p("}")
    p("")
    p("thermite::for_each_float_const!(impl_consts);")
    for fmt in ("f32", "f64"):
        # A double-double built from `fmt` carries twice the mantissa, so its
        # epsilon is 2^-105 for f64 (not 2^-52) and 2^-47 for f32.
        mant = 2 * FMT[fmt][0]
        nearest = FMT[fmt][1]
        p("")
        p(f"impl_consts!({fmt} {{")
        for name, val, _ in CONSTS:
            hi, lo = split(exact(value(name, val, mant)), nearest)
            if name == "NEG_ZERO":
                hi = -0.0
            p(f'    {name} = ("{hi.hex()}", "{lo.hex()}"),')
        p("});")
    for fmt in ("f32", "f64"):
        nearest = FMT[fmt][1]
        p("")
        p(f"impl_consts!(LOG {fmt} [")
        for b in LOG_TABLE_BASES:
            hi, lo = split(exact(1 / mp.log(b)), nearest)
            p(f'    ("{hi.hex()}", "{lo.hex()}"),  // 1/ln({b})')
        p("],")
        p(LN_2_EXTENDED_DOC[fmt])
        p("[" + ", ".join(f'"{v}"' for v in LN_2_EXTENDED[fmt]) + "]);")
    p("")
    return "\n".join(w)


# --- 3/4. thermite-interval --------------------------------------------------


def gen_interval_consts():
    w = []
    p = w.append
    p(GENERATED)
    p("//! Enclosure constants: exact `(RD(c), RU(c))` pairs for every [`FloatConsts`]")
    p("//! name, meaning the two consecutive floats bracketing the true mathematical")
    p("//! value, so that pi _as an interval_ actually contains pi, one ulp wide, and an")
    p("//! exactly representable constant (`EPSILON`, `FRAC_1_4`, ...) is degenerate.")
    p("//!")
    p("//! The pairs live in `consts_table.rs`. Both that file and this one come from")
    p("//! `gen_consts.py` at the workspace root, which computes each constant from its")
    p("//! mathematical definition with mpmath at 80 digits and brackets it by exact")
    p("//! rational comparison, with no float rounding and no \"step one ulp and hope\"")
    p("//! anywhere. The `bounded_consts!` machinery is hand-written in `macros.rs`.")
    p("//!")
    p("//! Structure mirrors thermite-compensated's `SplitFloatConsts`: element impls")
    p("//! (`f32`/`f64`) from the table, lifted to `Vector<R>` through one")
    p("//! splat-carrier pair per constant name.")
    p("")
    p("#[macro_use]")
    p("mod macros;")
    p("")
    p("use core::marker::PhantomData;")
    p("")
    p("use thermite::prelude::*;")
    p("use thermite::register::FloatRegister;")
    p("use thermite::vector::{SplatConst, const_splat};")
    p("")
    p("thermite::for_each_float_const!(bounded_consts);")
    p("")
    return "\n".join(w)


def gen_interval_table():
    w = []
    p = w.append
    p(GENERATED)
    p("//")
    p("// Exact enclosure pairs (RD(c), RU(c)) for every `FloatConsts` constant,")
    p("// decided by exact rational comparison against 80-digit mpmath values.")
    p("// Degenerate pairs mark exactly representable constants.")
    p("")
    for fmt in ("f32", "f64"):
        mant = FMT[fmt][0]
        p("#[rustfmt::skip]")
        p(f"pub(crate) mod {fmt}_table {{")
        for name, val, _ in CONSTS:
            if name == "NEG_ZERO":
                lit = bits_lit(-0.0, fmt)
                p(f"    pub const NEG_ZERO: ({fmt}, {fmt}) = ({lit}, {lit}); // -0.0 (exact)")
                continue
            true = exact(value(name, val, mant))
            lo, hi = bracket(true, fmt)
            tag = "exact" if lo == hi else "RD/RU"
            approx = mp.nstr(mp.mpf(true.numerator) / true.denominator, 25)
            p(f"    pub const {name}: ({fmt}, {fmt}) = ({bits_lit(lo, fmt)}, {bits_lit(hi, fmt)}); // {approx} ({tag})")
        p("}")
        p("")
    p("/// Correctly rounded (nearest, ties-to-even) point values of every constant,")
    p("/// i.e. what a `FloatConsts` value should be bit-for-bit. Audit reference only.")
    p("#[doc(hidden)]")
    p("pub mod nearest {")
    for fmt in ("f32", "f64"):
        mant, nearest, _, _, _ = FMT[fmt]
        p("    #[rustfmt::skip]")
        p(f"    pub mod {fmt} {{")
        for name, val, _ in CONSTS:
            v = -0.0 if name == "NEG_ZERO" else nearest(exact(value(name, val, mant)))
            p(f"        pub const {name}: {fmt} = {bits_lit(v, fmt)};")
        p("    }")
    p("}")
    p("")
    return "\n".join(w)


# --- driver ------------------------------------------------------------------

# --- 5/6. Bernoulli numbers --------------------------------------------------
#
# Unlike everything above, these are not mpmath values: Bernoulli numbers are exact
# rationals, so they are built with `Fraction` and rounded once, the same way the rest of
# the file converts.
#
# Generation lives here rather than in Rust because the recurrence needs bignums even
# where the results do not. Boost's tangent-number recurrence overflows any fixed-width
# integer far earlier than the outputs do: T_20 already needs 39 digits, while reduced
# B_2n numerators stay inside i128 through B_58. Boost therefore runs that recurrence in
# floating point with a scale factor to keep it from overflowing; Python just uses
# bignums and emits the values.


def tangent_numbers(m):
    """`T_1 .. T_m`, exact integers, by the standard triangle recurrence."""
    t = [0] * (m + 2)
    t[1] = 1
    out = [0] * (m + 1)
    out[1] = 1
    for i in range(2, m + 1):
        t[1] *= i - 1
        for j in range(2, i + 1):
            t[j] = t[j] * (i - j) + t[j - 1] * (i - j + 2)
        out[i] = t[i]
    return out


def bernoulli_even(count):
    """`B_0, B_2, ..., B_{2(count-1)}` as exact Fractions, via the tangent numbers:

        B_2n = (-1)^(n+1) * 2n * T_n / (2^2n * (2^2n - 1))

    Odd-index Bernoulli numbers past B_1 are all zero and B_1 is convention-dependent,
    so neither is generated - see the emitted module docs."""
    t = tangent_numbers(count)
    out = [Fraction(1)]
    for i in range(1, count):
        p2 = 1 << (2 * i)
        b = Fraction(2 * i * t[i], p2 * (p2 - 1))
        out.append(b if i % 2 else -b)
    return out


def finite_in(fmt, frac):
    """`frac` rounded to `fmt`, or None if it rounds to infinity."""
    try:
        v = FMT[fmt][1](frac)
    except (OverflowError, ValueError):
        return None
    return v if abs(v) != float("inf") else None


_BERNOULLI = None


def bernoulli_table(fmt):
    """`B_2, B_4, ...`, every `B_2n` with `n >= 1` that is finite in `fmt`, as exact
    Fractions. `|B_2n|` grows factorially, so this terminates: the last finite one is
    B_64 for f32 and B_258 for f64.

    B_0 = 1 is skipped along with B_1. B_0 and B_1 co-occur in practice. Any formula that
    indexes the sequence from 0 (Faulhaber, the binomial recurrence, the Bernoulli
    polynomials) reaches B_1 at k = 1, and a formula that skips B_1 (Euler-Maclaurin, the
    asymptotic series, the zeta identity) starts at B_2 and never wanted B_0 either. So
    anything needing B_0 already special-cases the head of the sequence for B_1's sake."""
    global _BERNOULLI
    if _BERNOULLI is None:
        # 140 entries reaches B_278, comfortably past f64's last finite B_258.
        _BERNOULLI = bernoulli_even(140)
    out = []
    for fr in _BERNOULLI[1:]:
        if finite_in(fmt, fr) is None:
            break
        out.append(fr)
    return out


def rust_float_literal(v, fmt):
    """Shortest decimal literal that parses back to exactly `v` in `fmt`.

    Rust parses float literals with correct rounding, so a shortest round-tripping
    decimal is exact. Hex is reserved for the double-double splits, where it is what
    keeps the two limbs unambiguous."""
    if fmt == "f64":
        s = repr(v)
    else:
        s = next(
            f"{v:.{p}g}"
            for p in range(1, 18)
            if struct.unpack("<f", struct.pack("<f", float(f"{v:.{p}g}")))[0] == v
        )
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s


BERNOULLI_MODULE_DOC = r"""//! Bernoulli numbers `$B_{2n}$`, as one static table per float format.
//!
//! **The tables start at `$B_2$`**, so entry `i` is `$B_{2i+2}$`. They are even-index
//! only: every odd-index Bernoulli number past `$B_1$` is zero, so storing them would
//! double the table for nothing.
//!
//! ```
//! use thermite_special::tables::bernoulli::BernoulliNumbers;
//!
//! assert_eq!(f64::B2N[0], 1.0 / 6.0);           // B_2
//! assert_eq!(f64::B2N[2], 1.0 / 42.0);          // B_6
//! ```
//!
//! # `$B_0$` and `$B_1$` are deliberately absent
//!
//! `$B_1$` is the single value the two competing conventions disagree on: `$-1/2$` if
//! you take the generating function to be `$x/(e^x - 1)$`, `$+1/2$` if you take it to be
//! `$x/(1 - e^{-x})$` (Knuth has argued in print for the latter). Every _other_ Bernoulli
//! number is identical under both, so omitting `$B_1$` makes this table convention-free
//! rather than convention-bearing.
//!
//! `$B_0 = 1$` is not contested, but it goes with it, because the two co-occur. A formula
//! that indexes the sequence from zero (Faulhaber's sum of powers, the binomial
//! recurrence, the Bernoulli polynomials) reaches `$B_1$` at `$k = 1$` and therefore
//! already special-cases the head of the sequence. A formula that skips `$B_1$`
//! (Euler-Maclaurin, the `$\ln\Gamma$` / `$\psi$` asymptotic series, the `$\zeta(2n)$`
//! identity) starts at `$B_2$` and never wanted `$B_0$` either. Nothing sits in the gap,
//! so the table holds exactly the values that need a table.
//!
//! Callers who want the head should let their heart guide them on `$B_1 = \pm\tfrac{1}{2}$`
//! and write `$B_0 = 1$` beside it.
//!
//! # The table ends where the format does
//!
//! `$|B_{2n}|$` grows factorially,
//!
//! ```math
//! |B_{2n}| = \frac{2\,(2n)!}{(2\pi)^{2n}}\,\zeta(2n)
//!     \sim 4\sqrt{\pi n}\left(\frac{n}{\pi e}\right)^{2n}
//! ```
//!
//! with consecutive terms growing by roughly `$n^2/\pi^2$`, so each format has a _last_
//! representable Bernoulli number and nothing beyond it to return.
//!
//! The tables stop exactly there, which means **`B2N.len()` is the overflow boundary**:
//! `B2N.get(i)` is `None` precisely where the value would be infinite. There is no
//! overflow policy, no error type and no limit constant, because the slice length
//! already carries that information.
//!
//! There is no underflow at the other end. `$|B_{2n}|$` bottoms out at
//! `$B_6 = 1/42$` and grows monotonically after it, so no entry is denormal.
//!
//! | format | entries | first | last finite | first to overflow |
//! |---|---|---|---|---|
//! | `f32` | 32 | `$B_2$` | `$B_{64}$` | `$B_{66}$` |
//! | `f64` | 129 | `$B_2$` | `$B_{258}$` | `$B_{260}$` |
//!
//! `thermite-compensated` implements the same trait for `Compensated<f32>` and
//! `Compensated<f64>` under its `special` feature. Those tables are the SAME lengths: a
//! double-double carries twice the mantissa but the same exponent range, so widening the
//! type buys precision, not reach."""


def gen_special_bernoulli():
    w = []
    p = w.append
    p(GENERATED)
    p(BERNOULLI_MODULE_DOC)
    p("")
    p("use thermite::element::FloatElement;")
    p("")
    p("/// Static Bernoulli number tables for a float format.")
    p("///")
    p("/// Implemented for `f32` and `f64` here, and for `Compensated<f32>` /")
    p("/// `Compensated<f64>` by `thermite-compensated` under its `special` feature.")
    p("pub trait BernoulliNumbers: FloatElement {")
    p(r"    /// `$B_2, B_4, B_6, \ldots$`, every even-index Bernoulli number finite in `Self`,")
    p(r"    /// starting at `$B_2$`, so that entry `i` is `$B_{2i+2}$`.")
    p("    ///")
    p(r"    /// See the [module docs](self) for why the table ends where it does, and why")
    p(r"    /// `$B_0$` and `$B_1$` are not in it.")
    p("    const B2N: &'static [Self];")
    p("}")
    p("")
    p(r"/// `$B_{2n}$`, or `None` when it is not tabulated: either `$n = 0$`, or `$B_{2n}$`")
    p("/// overflows `E`.")
    p("///")
    p(r"/// The argument is `n` as in `$B_{2n}$`, following the mathematics rather than the")
    p(r"/// slice index, so `bernoulli_b2n::<f64>(1)` is `$B_2$`, the first entry. Reach for")
    p(r"/// [`BernoulliNumbers::B2N`] directly when iterating, where entry `i` is `$B_{2i+2}$`.")
    p("#[inline]")
    p("#[must_use]")
    p("pub fn bernoulli_b2n<E: BernoulliNumbers>(n: usize) -> Option<E> {")
    p("    E::B2N.get(n.checked_sub(1)?).copied()")
    p("}")
    for fmt in ("f32", "f64"):
        table = bernoulli_table(fmt)
        nearest = FMT[fmt][1]
        p("")
        p(f"impl BernoulliNumbers for {fmt} {{")
        p("    #[rustfmt::skip]")
        p(f"    const B2N: &'static [{fmt}] = &[")
        for k, fr in enumerate(table):
            lit = rust_float_literal(nearest(fr), fmt)
            p(f"        {lit},  // B_{2 * (k + 1)}")
        p("    ];")
        p("}")
    p("")
    return "\n".join(w)


def factorial_table(fmt):
    """`0!, 1!, 2!, ...`, every factorial finite in `fmt`, as exact Fractions. `n!`
    grows factorially by definition, so this terminates: the last finite one is 34!
    for f32 and 170! for f64."""
    out = []
    f = Fraction(1)
    n = 0
    while finite_in(fmt, f) is not None:
        out.append(f)
        n += 1
        f *= n
    return out


FACTORIAL_MODULE_DOC = r"""//! Factorials `$n!$`, as one static table per float format.
//!
//! Entry `i` is `$i!$` (so the table starts `1, 1, 2, 6, ...`), correctly rounded once
//! from the exact integer. Tabulating rather than accumulating is an accuracy decision
//! as much as a speed one: a running product rounds at every step, while the table entry
//! is the nearest float to the true value.
//!
//! # The table ends where the format does
//!
//! Each format has a last representable factorial and nothing beyond it to return, so
//! **`FACTORIALS.len()` is the overflow boundary**: `FACTORIALS.get(n)` is `None`
//! precisely where `$n!$` would be infinite. There is no overflow policy, no error type
//! and no limit constant, because the slice length already carries that information.
//!
//! | format | entries | last finite | first to overflow |
//! |---|---|---|---|
//! | `f32` | 35 | `$34!$` | `$35!$` |
//! | `f64` | 171 | `$170!$` | `$171!$` |"""


def gen_special_factorial():
    w = []
    p = w.append
    p(GENERATED)
    p(FACTORIAL_MODULE_DOC)
    p("")
    p("use thermite::element::FloatElement;")
    p("")
    p("/// Static factorial tables for a float format.")
    p("pub trait Factorials: FloatElement {")
    p(r"    /// `$0!, 1!, 2!, \ldots$`, every factorial finite in `Self`, so entry `i` is `$i!$`.")
    p("    ///")
    p(r"    /// See the [module docs](self) for why the table ends where it does.")
    p("    const FACTORIALS: &'static [Self];")
    p("}")
    p("")
    p(r"/// `$n!$`, or `None` when it overflows `E`.")
    p("#[inline]")
    p("#[must_use]")
    p("pub fn factorial<E: Factorials>(n: usize) -> Option<E> {")
    p("    E::FACTORIALS.get(n).copied()")
    p("}")
    for fmt in ("f32", "f64"):
        table = factorial_table(fmt)
        nearest = FMT[fmt][1]
        p("")
        p(f"impl Factorials for {fmt} {{")
        p("    #[rustfmt::skip]")
        p(f"    const FACTORIALS: &'static [{fmt}] = &[")
        for k, fr in enumerate(table):
            lit = rust_float_literal(nearest(fr), fmt)
            p(f"        {lit},  // {k}!")
        p("    ];")
        p("}")
    p("")
    return "\n".join(w)


def gen_compensated_bernoulli():
    w = []
    p = w.append
    p(GENERATED)
    p("//! Bernoulli numbers at double-double precision.")
    p("//!")
    p("//! The `thermite-special` [`BernoulliNumbers`] tables, split into `(value, error)`")
    p(r"//! limbs. Entry `i` is `$B_{2i+2}$`, same as there.")
    p("//!")
    p(r"//! The lengths match the underlying format's exactly: a double-double carries twice")
    p(r"//! the mantissa but the SAME exponent range, so `Compensated<f64>` runs out at")
    p(r"//! `$B_{260}$` just as `f64` does. Widening buys precision, not reach.")
    p("")
    p("use thermite_special::tables::bernoulli::BernoulliNumbers;")
    p("")
    p("use crate::Compensated;")
    for fmt in ("f32", "f64"):
        table = bernoulli_table(fmt)
        nearest = FMT[fmt][1]
        p("")
        p(f"impl BernoulliNumbers for Compensated<{fmt}> {{")
        p("    #[rustfmt::skip]")
        p(f"    const B2N: &'static [Compensated<{fmt}>] = &[")
        for k, fr in enumerate(table):
            hi, lo = split(fr, nearest)
            p(
                f"        Compensated {{ value: hexf::hex{fmt}!(\"{hi.hex()}\"),"
                f" error: hexf::hex{fmt}!(\"{lo.hex()}\") }},  // B_{2 * (k + 1)}"
            )
        p("    ];")
        p("}")
    p("")
    return "\n".join(w)


POLYLOG_MODULE_DOC = r"""//! Constants behind the polylogarithm kernel: `$\zeta$` at the positive integers and the
//! Stieltjes constants, one table per float format.
//!
//! # `ZETA_INT` ends where the format does
//!
//! Entry `i` is `$\zeta(i + 2)$`. The table stops at the last `$n$` for which
//! `$\zeta(n)$` is distinguishable from 1 in the format: `$\zeta(n) - 1 \approx 2^{-n}$`, so
//! past the table the nearest float is exactly `1.0`, and a kernel reads that value for
//! every order beyond it without a branch worth having. `ZETA_INT.len() + 1` is the last
//! tabulated `$n$`.
//!
//! | format | entries | last tabulated |
//! |---|---|---|
//! | `f32` | 23 | `$\zeta(24)$` |
//! | `f64` | 52 | `$\zeta(53)$` |
//!
//! # `STIELTJES`
//!
//! `$\gamma_0, \gamma_1, \ldots$` in the Laurent expansion about the pole,
//!
//! ```math
//! \zeta(1 + \varepsilon) - \frac{1}{\varepsilon} = \sum_{k \ge 0} \frac{(-1)^k}{k!}\gamma_k\,\varepsilon^k ,
//! ```
//!
//! which is entire, so the sum converges for every `$\varepsilon$`. The kernel uses it for
//! `$|\varepsilon| \le 1/10$`, where 24 terms hold binary64 accuracy."""


def gen_special_polylog():
    w = []
    p = w.append
    p(GENERATED)
    p(POLYLOG_MODULE_DOC)
    p("")
    p("use thermite::element::FloatElement;")
    p("")
    p("/// Static polylogarithm constant tables for a float format.")
    p("pub trait PolylogConsts: FloatElement {")
    p(r"    /// `$\zeta(n)$` for `$n = 2, 3, \ldots$`. Entry `i` is `$\zeta(i + 2)$`. See the [module docs](self).")
    p("    const ZETA_INT: &'static [Self];")
    p(r"    /// The Stieltjes constants `$\gamma_0, \gamma_1, \ldots$`. Entry `i` is `$\gamma_i$`.")
    p("    const STIELTJES: &'static [Self];")
    p("}")
    for fmt in ("f32", "f64"):
        nearest = FMT[fmt][1]
        p("")
        p(f"impl PolylogConsts for {fmt} {{")
        p("    #[rustfmt::skip]")
        p(f"    const ZETA_INT: &'static [{fmt}] = &[")
        with mp.workdps(60):
            n = 2
            while True:
                v = nearest(exact(mp.zeta(n)))
                if v == 1.0:
                    break
                p(f"        {rust_float_literal(v, fmt)},  // zeta({n})")
                n += 1
        p("    ];")
        p("")
        p("    #[rustfmt::skip]")
        p(f"    const STIELTJES: &'static [{fmt}] = &[")
        with mp.workdps(60):
            for k in range(24):
                v = nearest(exact(mp.stieltjes(k)))
                p(f"        {rust_float_literal(v, fmt)},  // gamma_{k}")
        p("    ];")
        p("}")
    p("")
    return "\n".join(w)


# --- 9. thermite: crates/thermite/src/math/base_consts.rs ----------------------
#
# Per-base constants for `Const<N>` (`math/base.rs`), `n = 2..=32`, row `n - 2`:
#
#   [log2(n), log_n(2) hi, log_n(2) lo, ln(n), 1 / ln(n)]
#
# `log_n(2) = 1 / log2(n)` split Cody-Waite style (the high word with its low 11 (f64) /
# 8 (f32) mantissa bits clear, so `k * hi` is exact for the integer `k` the reduction
# forms, FMA or not) serves both directions: the exponential's reduction
# (`n^x = 2^k e^r`, `r = x ln n - k ln 2` formed with the split negated) and the
# logarithm's `log_n(x) = (k + f) * log_n(2)`.

LOG_N_MAX = 32


def cody_waite_split(true, fmt, guard_bits):
    """(hi, lo) with `hi` the nearest float whose low `guard_bits` mantissa bits are
    clear, so `k * hi` is exact for any integer `|k| < 2^guard_bits` without an FMA
    (the reduction's `k * hi` on a backend without one), and `lo = RN(c - hi)`."""
    _, nearest, _, bits, _ = FMT[fmt]
    hi = nearest(true)
    mask = ~((1 << guard_bits) - 1)
    if fmt == "f64":
        hi = struct.unpack("<d", struct.pack("<Q", bits(hi) & mask))[0]
    else:
        hi = f32_from_bits(bits(hi) & mask)
    lo = nearest(true - Fraction(hi))
    return hi, lo


def gen_base_consts():
    w = []
    p = w.append
    p(GENERATED)
    p("//")
    p("// The per-base constant rows behind `Const<N>` in `base.rs`; see `gen_base_consts`")
    p("// in that script for the columns. `n = 2..=32`, row `n - 2`.")
    p("#![allow(clippy::approx_constant, clippy::excessive_precision, clippy::unreadable_literal)]")
    p("")
    p("/// The bases `Const<N>` has rows for.")
    p(f"pub const LOG_N_MAX: usize = {LOG_N_MAX};")
    for fmt in ("f32", "f64"):
        _, nearest, _, _, _ = FMT[fmt]
        p("")
        p("/// `[log2(n), log_n(2) hi, log_n(2) lo, ln(n), 1 / ln(n)]` for `n = 2..=32`; the")
        p("/// high word has its low mantissa bits clear (Cody-Waite), see the generator.")
        p("#[rustfmt::skip]")
        p(f"pub const LOG_N_{fmt.upper()}: [[{fmt}; 5]; {LOG_N_MAX - 1}] = [")
        guard = 11 if fmt == "f64" else 8
        for n in range(2, LOG_N_MAX + 1):
            ln_n = exact(mp.log(n))
            log2_n = exact(mp.log(n) / mp.log(2))
            logn_2 = exact(mp.log(2) / mp.log(n))
            inv_ln = exact(1 / mp.log(n))
            hi, lo = cody_waite_split(logn_2, fmt, guard)
            row = [nearest(log2_n), hi, lo, nearest(ln_n), nearest(inv_ln)]
            p(f"    [{', '.join(bits_lit(v, fmt) for v in row)}], // {n}")
        p("];")
    p("")
    return "\n".join(w)


# --- 10. thermite-curves: crates/thermite-curves/src/window/coeffs.rs ----------
#
# Cosine-sum window tables. Each is given as its source prints it (decimal strings, or an
# exact ratio), and everything below is exact rational arithmetic: unit-peak normalization,
# and the edge Taylor coefficients `CosineSum` evaluates,
#
#   w = sum_j c_j e^j,   e = cos(pi d / R) - 1,   c_j = sum_k (-1)^k a_k t(k, j),
#
# with t(k, j) the coefficient of e^j in T_k(1 + e). A coefficient the design makes zero is
# therefore exactly zero. `coeffs` is each a_k correctly rounded; `edge`/`edge_lo` the
# double-word split of each c_j.

NUTTALL = "Nuttall"
HEINZEL = "Heinzel"

# (name, doc, values, unit_peak). `values` are decimal strings, or Fractions. `unit_peak` divides
# by the exact sum (Heinzel prints the flat-tops with a_0 = 1).
WINDOW_TABLES = [
    ("HAMMING", "Hamming, `(0.54, 0.46)`, -42.7 dB. Heinzel.", ["0.54", "0.46"], False),
    ("HAMMING_EQUIRIPPLE", "Equiripple Hamming, -43.2 dB. Nuttall.", ["0.53836", "0.46164"], False),
    ("BLACKMAN", "Blackman, `(0.42, 0.5, 0.08)`, -58.1 dB. Nuttall.", ["0.42", "0.5", "0.08"], False),
    (
        "EXACT_BLACKMAN",
        "Exact Blackman, `(7938, 9240, 1430)/18608`, -68.2 dB. Nuttall.",
        [Fraction(7938, 18608), Fraction(9240, 18608), Fraction(1430, 18608)],
        False,
    ),
    (
        "NUTTALL3",
        r"`$\cos^4$`, -46.7 dB, fastest 3-term decay. Nuttall, Heinzel `Nuttall3`.",
        ["0.375", "0.5", "0.125"],
        False,
    ),
    (
        "NUTTALL3A",
        "Nuttall's 3-term with continuous first derivative, -64.2 dB. Nuttall.",
        ["0.40897", "0.5", "0.09103"],
        False,
    ),
    (
        "NUTTALL3B",
        "Nuttall's minimum 3-term, -71.5 dB (Wikipedia's 3-term \"Blackman-Harris\"). Nuttall.",
        ["0.4243801", "0.4973406", "0.0782793"],
        False,
    ),
    (
        "HARRIS3",
        "Harris's 3-term minimum, -70.8 dB as measured by Nuttall. Nuttall.",
        ["0.42323", "0.49755", "0.07922"],
        False,
    ),
    (
        "HARRIS3_61",
        "Harris's 3-term \"-61 dB\", -62.1 dB as measured by Nuttall. Nuttall.",
        ["0.44959", "0.49364", "0.05677"],
        False,
    ),
    (
        "NUTTALL4",
        r"`$\cos^6$`, -60.9 dB, fastest 4-term decay. Heinzel `Nuttall4`.",
        ["0.3125", "0.46875", "0.1875", "0.03125"],
        False,
    ),
    (
        "NUTTALL4A",
        "Nuttall's 4-term with continuous third derivative, -82.6 dB. Nuttall.",
        ["0.338946", "0.481973", "0.161054", "0.018027"],
        False,
    ),
    (
        "NUTTALL4B",
        "Nuttall's 4-term with continuous first derivative (\"Nuttall\" in most references),\n-93.3 dB. Nuttall.",
        ["0.355768", "0.487396", "0.144232", "0.012604"],
        False,
    ),
    (
        "NUTTALL4C",
        "Nuttall's minimum 4-term, Blackman-Nuttall (scipy `nuttall`), -98.2 dB. Nuttall.",
        ["0.3635819", "0.4891775", "0.1365995", "0.0106411"],
        False,
    ),
    (
        "BLACKMAN_HARRIS",
        "The 4-term Blackman-Harris (scipy and MATLAB `blackmanharris`), -92 dB. Nuttall.",
        ["0.35875", "0.48829", "0.14128", "0.01168"],
        False,
    ),
    ("HARRIS4_74", "Harris's 4-term \"-74 dB\". Nuttall.", ["0.40217", "0.49703", "0.09892", "0.00188"], False),
    ("SFT3F", "Heinzel `SFT3F`, fast-decaying flat-top, -31.7 dB.", ["0.26526", "0.5", "0.23474"], False),
    ("SFT4F", "Heinzel `SFT4F`, -44.7 dB.", ["0.21706", "0.42103", "0.28294", "0.07897"], False),
    ("SFT5F", "Heinzel `SFT5F`, -57.3 dB.", ["0.1881", "0.36923", "0.28702", "0.13077", "0.02488"], False),
    ("SFT3M", "Heinzel `SFT3M`, minimum-sidelobe flat-top, -44.2 dB.", ["0.28235", "0.52105", "0.19659"], False),
    ("SFT4M", "Heinzel `SFT4M`, -66.5 dB.", ["0.241906", "0.460841", "0.255381", "0.041872"], False),
    (
        "SFT5M",
        "Heinzel `SFT5M`, -89.9 dB.",
        ["0.209671", "0.407331", "0.281225", "0.092669", "0.0091036"],
        False,
    ),
    (
        "FTNI",
        "National Instruments flat-top, as given by Heinzel `FTNI`, -44.4 dB.",
        ["0.2810639", "0.5208972", "0.1980399"],
        False,
    ),
    (
        "FTHP",
        "The older HP flat-top, Heinzel `FTHP`, -70.4 dB.",
        ["1.0", "1.912510941", "1.079173272", "0.1832630879"],
        True,
    ),
    (
        "FTSRS",
        "Stanford Research SR785 flat-top, Heinzel `FTSRS`, -76.6 dB.",
        ["1.0", "1.93", "1.29", "0.388", "0.028"],
        True,
    ),
    (
        "FLATTOP",
        "MATLAB and scipy `flattop`. From scipy's `flattop`.",
        ["0.21557895", "0.41663158", "0.277263158", "0.083578947", "0.006947368"],
        False,
    ),
    ("HFT70", "Heinzel `HFT70`, -70.4 dB.", ["1.0", "1.90796", "1.07349", "0.18199"], True),
    ("HFT95", "Heinzel `HFT95`, -95.0 dB.", ["1.0", "1.9383379", "1.3045202", "0.4028270", "0.0350665"], True),
    ("HFT90D", "Heinzel `HFT90D`, -90.2 dB.", ["1.0", "1.942604", "1.340318", "0.440811", "0.043097"], True),
    (
        "HFT116D",
        "Heinzel `HFT116D`, -116.8 dB.",
        ["1.0", "1.9575375", "1.4780705", "0.6367431", "0.1228389", "0.0066288"],
        True,
    ),
    (
        "HFT144D",
        "Heinzel `HFT144D`, -144.1 dB.",
        ["1.0", "1.96760033", "1.57983607", "0.81123644", "0.22583558", "0.02773848", "0.00090360"],
        True,
    ),
    (
        "HFT169D",
        "Heinzel `HFT169D`, -169.5 dB.",
        ["1.0", "1.97441842", "1.65409888", "0.95788186", "0.33673420", "0.06364621", "0.00521942", "0.00010599"],
        True,
    ),
    (
        "HFT196D",
        "Heinzel `HFT196D`, -196.2 dB.",
        [
            "1.0", "1.979280420", "1.710288951", "1.081629853", "0.448734314", "0.112376628", "0.015122992",
            "0.000871252", "0.000011896",
        ],
        True,
    ),
    (
        "HFT223D",
        "Heinzel `HFT223D`, -223.0 dB.",
        [
            "1.0", "1.98298997309", "1.75556083063", "1.19037717712", "0.56155440797", "0.17296769663",
            "0.03233247087", "0.00324954578", "0.00013801040", "0.00000132725",
        ],
        True,
    ),
    (
        "HFT248D",
        "Heinzel `HFT248D`, -248.4 dB.",
        [
            "1.0", "1.985844164102", "1.791176438506", "1.282075284005", "0.667777530266", "0.240160796576",
            "0.056656381764", "0.008134974479", "0.000624544650", "0.000019808998", "0.000000132974",
        ],
        True,
    ),
]

WINDOW_COEFFS_DOC = r"""//! Coefficient tables for [`CosineSum::from_table`](super::CosineSum::from_table).
//!
//! Each [`CosineTable`] holds the cosine coefficients `$a_k$` correctly rounded, and the edge
//! Taylor coefficients `$c_j$` that [`CosineSum`](super::CosineSum) evaluates, split into two
//! words. The `$c_j$` are formed from the published values in exact rational arithmetic, so a
//! coefficient the design makes zero is exactly zero."""

WINDOW_TRAIT_DOC = r"""Coefficient tables for [`CosineSum::from_table`](super::CosineSum::from_table), in the
centred form `$\sum_k a_k \cos(2\pi k x)$`, `$x \in [-1/2, 1/2]$`, all `$a_k$` positive.

Tables published with `$a_0 = 1$` (Heinzel's `FTHP`, `FTSRS` and `HFT*`) are divided by their
exact peak `$\sum_k a_k$`, so every table here peaks near 1. The others are as published, and
some peak a few units of the last printed digit off 1. Each entry's edge value
`$\sum_k (-1)^k a_k$` is exact to the published digits.

Sources: A. H. Nuttall, "Some windows with very good sidelobe behavior", IEEE Trans. ASSP
29(1), 1981 (cited "Nuttall"); G. Heinzel, A. Rudiger, R. Schilling, "Spectrum and spectral
density estimation by the Discrete Fourier transform (DFT), including a comprehensive list of
window functions and some new flat-top windows", MPI Hannover, 2002 (cited "Heinzel"). Peak
sidelobe levels are the sources' own."""


def shifted_chebyshev(k, j):
    """The coefficient of e^j in T_k(1 + e): k/(k + j) C(k + j, 2j) 2^j, and 1 for k = j = 0."""
    import math

    if j > k:
        return 0
    if k == 0:
        return 1
    return math.comb(k + j, 2 * j) * 2**j * k // (k + j)


def window_table(values, unit_peak):
    a = [v if isinstance(v, Fraction) else Fraction(v) for v in values]
    if unit_peak:
        peak = sum(a)
        a = [x / peak for x in a]
    edge = [sum((-1) ** k * x * shifted_chebyshev(k, j) for k, x in enumerate(a)) for j in range(len(a))]
    return a, edge


def hex_lit(v, fmt):
    return "0.0" if v == 0 else f'hexf::hex{fmt}!("{v.hex()}")'


def gen_special_window_coeffs():
    w = []
    p = w.append
    p(GENERATED)
    p(WINDOW_COEFFS_DOC)
    p("")
    p("use super::CosineTable;")
    p("")
    p(doc_lines(WINDOW_TRAIT_DOC, ""))
    p("pub trait CosineSumCoeffs: Sized {")
    for name, doc, values, unit in WINDOW_TABLES:
        a, edge = window_table(values, unit)
        e0 = edge[0]
        note = "Zero edge." if e0 == 0 else f"Edge {float(e0):.2g}."
        p(doc_lines(f"{doc} {note}", "    "))
        p(f"    const {name}: CosineTable<Self, {len(a)}>;")
    p("}")
    for fmt in ("f32", "f64"):
        nearest = FMT[fmt][1]
        p("")
        p(f"impl CosineSumCoeffs for {fmt} {{")
        for name, _, values, unit in WINDOW_TABLES:
            a, edge = window_table(values, unit)
            splits = [split(c, nearest) for c in edge]
            p("    #[rustfmt::skip]")
            p(f"    const {name}: CosineTable<{fmt}, {len(a)}> = CosineTable {{")
            p("        coeffs: [")
            for x in a:
                p(f"            {hex_lit(nearest(x), fmt)},")
            p("        ],")
            p("        edge: [")
            for hi, _ in splits:
                p(f"            {hex_lit(hi, fmt)},")
            p("        ],")
            p("        edge_lo: [")
            for _, lo in splits:
                p(f"            {hex_lit(lo, fmt)},")
            p("        ],")
            p("    };")
        p("}")
    p("")
    return "\n".join(w)


# --- 11. thermite-quadrature: crates/thermite-quadrature/src/tables/gauss_legendre.rs -------
#
# Gauss-Legendre rules on [-1, 1] as half-tables: the positive nodes and their weights, the
# rule being symmetric. Roots of P_n by Newton from Tricomi's seed at 60 digits.

GAUSS_LEGENDRE_SIZES = (2, 8, 16, 32)


def gauss_legendre_half(n):
    with mp.workdps(60):
        out = []
        for i in range(n // 2):
            x = mp.cos(mp.pi * (i + mp.mpf(3) / 4) / (n + mp.mpf(1) / 2))
            for _ in range(100):
                p, dp = mp.legendre(n, x), mp.diff(lambda t: mp.legendre(n, t), x)
                step = p / dp
                x -= step
                if abs(step) < mp.mpf(10) ** -55:
                    break
            dp = mp.diff(lambda t: mp.legendre(n, t), x)
            out.append((exact(x), exact(2 / ((1 - x * x) * dp * dp))))
        return out


GAUSS_LEGENDRE_DOC = r"""//! Gauss-Legendre rules on `$[-1, 1]$`, as half-tables.
//!
//! Each rule is symmetric, so only its positive nodes are stored, with their weights:
//! `$\int_{-1}^1 f \approx \sum_i w_i (f(x_i) + f(-x_i))$`. An `n`-point rule integrates
//! polynomials through degree `2n - 1` exactly, and converges exponentially on an integrand
//! analytic around the interval."""


def gen_special_gauss_legendre():
    w = []
    p = w.append
    p(GENERATED)
    p(GAUSS_LEGENDRE_DOC)
    p("")
    p("/// Gauss-Legendre half-tables for a float format: `[node, weight]` pairs, nodes descending.")
    p("pub trait GaussLegendreTables: Sized + Copy + 'static {")
    for n in GAUSS_LEGENDRE_SIZES:
        p(f"    /// The {n}-point rule.")
        p(f"    const GL{n}: [[Self; 2]; {n // 2}];")
    p("}")
    rules = {n: gauss_legendre_half(n) for n in GAUSS_LEGENDRE_SIZES}
    for fmt in ("f32", "f64"):
        nearest = FMT[fmt][1]
        p("")
        p(f"impl GaussLegendreTables for {fmt} {{")
        for n in GAUSS_LEGENDRE_SIZES:
            p("    #[rustfmt::skip]")
            p(f"    const GL{n}: [[{fmt}; 2]; {n // 2}] = [")
            for x, wt in rules[n]:
                p(f"        [{hex_lit(nearest(x), fmt)}, {hex_lit(nearest(wt), fmt)}],")
            p("    ];")
        p("}")
    p("")
    return "\n".join(w)


# --- 12. thermite-quadrature: crates/thermite-quadrature/src/tables/tanh_sinh.rs ------------
#
# Tanh-sinh (double exponential) nodes, levels 0 through TANH_SINH_LEVELS - 1. Level 0 is
# t = 1, 2, ... below T, level L >= 1 the odd multiples of 2^-L below T, with T the row-0
# length Boost uses (4 for binary32, 6 for binary64: the complement 1 - x underflows the
# smallest normal a little past it). With u = pi/2 sinh t and q = e^{-2u}:
#
#   x = (1 - q)/(1 + q),   1 - x = 2q/(1 + q),   w = 2 pi cosh t q/(1 + q)^2,
#
# which never overflow (Boost's e^u cosh u does, at depth). Deeper levels are formed at
# runtime from the same formulas.

TANH_SINH_LEVELS = 7
TANH_SINH_T = {"f32": 4, "f64": 6}


def tanh_sinh_rows(T):
    rows = []
    with mp.workdps(60):
        for level in range(TANH_SINH_LEVELS):
            ts = (
                [mp.mpf(i) for i in range(1, T)]
                if level == 0
                else [mp.mpf(2 * i + 1) / 2**level for i in range(T * 2 ** (level - 1)) if (2 * i + 1) < T * 2**level]
            )
            row = []
            for t in ts:
                q = mp.exp(-mp.pi * mp.sinh(t))
                row.append(
                    (exact((1 - q) / (1 + q)), exact(2 * q / (1 + q)), exact(2 * mp.pi * mp.cosh(t) * q / (1 + q) ** 2))
                )
            rows.append(row)
    return rows


TANH_SINH_DOC = r"""//! Tanh-sinh (double exponential) quadrature nodes on `$[-1, 1]$`, for
//! the integrators in [`thermite_quadrature`](crate).
//!
//! `$x = \tanh(\tfrac{\pi}{2}\sinh t)$` with weight `$w = \tfrac{\pi}{2}\cosh t / \cosh^2(\tfrac{\pi}{2}\sinh t)$`,
//! stored for `t > 0` (the rule is symmetric; `t = 0` is `x = 0`, `w = \pi/2`). Level 0 is
//! `t = 1, 2, \ldots` below [`TS_T_MAX`](TanhSinhTables::TS_T_MAX); level `L >= 1` adds the
//! odd multiples of `$2^{-L}$`. Each node carries both `x` and its complement `1 - x`, so a
//! point near an endpoint is placed by its distance from it."""


def gen_special_tanh_sinh():
    w = []
    p = w.append
    p(GENERATED)
    p(TANH_SINH_DOC)
    p("")
    p("/// Tanh-sinh nodes for a float format, levels `0..TS_LEVELS`, flattened; level `L` is")
    p("/// `TS_ROW[L]..TS_ROW[L + 1]`.")
    p("pub trait TanhSinhTables: Sized + Copy + 'static {")
    p("    /// Row 0 covers `t = 1, 2, ...` below this; every level stops below it.")
    p("    const TS_T_MAX: u32;")
    p("    /// Levels tabulated.")
    p(f"    const TS_LEVELS: usize = {TANH_SINH_LEVELS};")
    p("    /// Start of each level in the flattened arrays, and their length last.")
    p(f"    const TS_ROW: [usize; {TANH_SINH_LEVELS + 1}];")
    p("    /// The abscissas `x`.")
    p("    const TS_X: &'static [Self];")
    p("    /// Their complements `1 - x`.")
    p("    const TS_XC: &'static [Self];")
    p("    /// The weights.")
    p("    const TS_W: &'static [Self];")
    p("}")
    for fmt in ("f32", "f64"):
        nearest = FMT[fmt][1]
        rows = tanh_sinh_rows(TANH_SINH_T[fmt])
        starts = [0]
        for r in rows:
            starts.append(starts[-1] + len(r))
        p("")
        p(f"impl TanhSinhTables for {fmt} {{")
        p(f"    const TS_T_MAX: u32 = {TANH_SINH_T[fmt]};")
        p(f"    const TS_ROW: [usize; {TANH_SINH_LEVELS + 1}] = {starts};")
        for name, idx in (("TS_X", 0), ("TS_XC", 1), ("TS_W", 2)):
            p("    #[rustfmt::skip]")
            p(f"    const {name}: &'static [{fmt}] = &[")
            for level, r in enumerate(rows):
                p(f"        // level {level}")
                for node in r:
                    p(f"        {hex_lit(nearest(node[idx]), fmt)},")
            p("    ];")
        p("}")
    p("")
    return "\n".join(w)


# --- 13. Kronrod extensions (shared by sections 14 and 15) ------------------------
#
# A Kronrod extension of a symmetric rule with p nodes S adds the p + 1 roots of the
# polynomial E of degree p + 1 for which Pi_S(x) E(x) is orthogonal to every polynomial of
# degree <= p; the combined interpolatory rule is then exact through degree 3p + 1 (3p + 2
# for odd p, by symmetry). E is solved for in the Legendre basis (well conditioned, unlike
# monomials), the moments by a Gauss-Legendre rule exact for them, and its roots interlace
# the nodes of S, one per gap. The weights integrate the Lagrange basis by another
# Gauss-Legendre rule. Every rule is checked here for its full degree of exactness against
# Legendre moments, which also verifies the extension nodes: interpolatory weights alone
# reach only degree N - 1.

KRONROD_DPS = 100


def legendre_all(n, x):
    """P_0(x) .. P_n(x) by the three-term recurrence."""
    P = [mp.mpf(1), x]
    for k in range(1, n):
        P.append(((2 * k + 1) * x * P[k] - k * P[k - 1]) / (k + 1))
    return P[: n + 1]


def gauss_legendre_full(n):
    """All n nodes (ascending) and weights of the Gauss-Legendre rule, at the working precision."""
    xs, ws = [], []
    tol = mp.mpf(10) ** (-mp.mp.dps + 5)
    for i in range(n):
        x = mp.cos(mp.pi * (i + mp.mpf(3) / 4) / (n + mp.mpf(1) / 2))
        for _ in range(200):
            P = legendre_all(n, x)
            step = P[n] / (n * (x * P[n] - P[n - 1]) / (x * x - 1))
            x -= step
            if abs(step) < tol:
                break
        if 2 * i + 1 == n:
            x = mp.mpf(0)
        P = legendre_all(n, x)
        dp = n * (x * P[n] - P[n - 1]) / (x * x - 1)
        xs.append(x)
        ws.append(2 / ((1 - x * x) * dp * dp))
    return xs[::-1], ws[::-1]


def kronrod_extend(S):
    """The p + 1 Kronrod extension nodes of the symmetric node set S (ascending)."""
    p = len(S)
    gx, gw = gauss_legendre_full((3 * p + 2) // 2 + 2)
    rows = []
    for t, g in zip(gx, gw):
        pi_s = mp.mpf(1)
        for s in S:
            pi_s *= t - s
        rows.append((g * pi_s, legendre_all(p + 1, t)))
    # E has the parity of p + 1, so only those coefficients; the odd moments constrain them.
    js = [j for j in range(p + 1) if (j - p - 1) % 2 == 0]
    ks = [k for k in range(p + 1) if k % 2 == 1]
    A = mp.matrix(len(ks), len(js))
    b = mp.matrix(len(ks), 1)
    for r, k in enumerate(ks):
        for c, j in enumerate(js):
            A[r, c] = mp.fsum(g * P[j] * P[k] for g, P in rows)
        b[r] = -mp.fsum(g * P[p + 1] * P[k] for g, P in rows)
    coef = mp.lu_solve(A, b)

    def E(x):
        P = legendre_all(p + 1, x)
        return P[p + 1] + mp.fsum(coef[c] * P[j] for c, j in enumerate(js))

    pos = [s for s in S if s > 0]
    edges = ([mp.mpf(0)] if p % 2 == 1 else []) + pos + [mp.mpf(1)]
    new = [mp.mpf(0)] if p % 2 == 0 else []
    for lo, hi in zip(edges[:-1], edges[1:]):
        assert E(lo) * E(hi) < 0, "Kronrod nodes must interlace"
        r = mp.findroot(E, (lo, hi), solver="anderson")
        assert lo < r < hi
        new.append(r)
    out = sorted(new + [-r for r in new if r != 0])
    assert len(out) == p + 1
    return out


def interpolatory_weights(X):
    """Weights of the interpolatory rule on the nodes X: the integrals of the Lagrange basis."""
    nq = len(X) // 2 + 2
    nq += nq % 2  # even: no node at 0, which X may hold
    gx, gw = gauss_legendre_full(nq)
    om = []
    for t in gx:
        v = mp.mpf(1)
        for x in X:
            v *= t - x
        om.append(v)
    W = []
    for i, xi in enumerate(X):
        d = mp.mpf(1)
        for k, xk in enumerate(X):
            if k != i:
                d *= xi - xk
        W.append(mp.fsum(g * o / (t - xi) for t, g, o in zip(gx, gw, om)) / d)
    return W


def check_exactness(X, W, degree):
    """The rule integrates P_0 .. P_degree exactly, and no further."""
    Ps = [legendre_all(degree + 2, x) for x in X]
    tol = mp.mpf(10) ** (-KRONROD_DPS + 40)
    for d in range(degree + 2):
        m = mp.fsum(w * P[d] for P, w in zip(Ps, W)) - (2 if d == 0 else 0)
        assert (abs(m) < tol) == (d <= degree or d % 2 == 1), (len(X), d)


def half_rule(X, *weight_sets):
    """The x >= 0 half of a symmetric rule as exact (x, 1 - x, w...) rows, ascending."""
    return [
        (exact(x), exact(1 - x), *(exact(ws[i]) for ws in weight_sets)) for i, x in enumerate(X) if x >= 0
    ]


# --- 14. thermite-quadrature: crates/thermite-quadrature/src/tables/gauss_kronrod.rs --------
#
# Gauss-Kronrod pairs: the n-point Gauss rule and its (2n + 1)-point Kronrod extension,
# sharing the Gauss nodes; |K - G| is the error estimate. Checked against Boost.Math's
# `gauss_kronrod` tables: every size's abscissas and Kronrod weights agree with its
# 115-digit values to 1e-81.

GAUSS_KRONROD_SIZES = (15, 21, 31, 41, 51, 61)


def gauss_kronrod_half(N):
    with mp.workdps(KRONROD_DPS):
        n = (N - 1) // 2
        gx, gw = gauss_legendre_full(n)
        K = sorted(gx + kronrod_extend(gx))
        wk = interpolatory_weights(K)
        check_exactness(K, wk, 3 * n + 1 + n % 2)
        wg = [gw[gx.index(x)] if x in gx else mp.mpf(0) for x in K]
        return half_rule(K, wk, wg)


GAUSS_KRONROD_DOC = r"""//! Gauss-Kronrod rules on `$[-1, 1]$`, as half-tables, for
//! the integrators in [`thermite_quadrature`](crate).
//!
//! The `$(2n + 1)$`-point Kronrod rule extends the `n`-point Gauss rule with `n + 1` nodes
//! that interlace its own, so one set of evaluations gives both estimates, and
//! `$|K - G|$` estimates the error of `G`. The Kronrod rule is exact through degree
//! `$3n + 1$` (`$3n + 2$` for odd `n`); the Gauss rule through `$2n - 1$`."""


def gen_special_gauss_kronrod():
    w = []
    p = w.append
    p(GENERATED)
    p(GAUSS_KRONROD_DOC)
    p("")
    p("/// Gauss-Kronrod half-tables for a float format: `[x, 1 - x, Kronrod weight, Gauss weight]`")
    p("/// rows for the nodes `x >= 0`, ascending from the centre `x = 0`. The centre's weights apply")
    p("/// once, every other row's to `f(x) + f(-x)`; the Gauss weight is 0 at a Kronrod-only node.")
    p("pub trait GaussKronrodTables: Sized + Copy + 'static {")
    for N in GAUSS_KRONROD_SIZES:
        p(f"    /// G{(N - 1) // 2}K{N}.")
        p(f"    const GK{N}: &'static [[Self; 4]];")
    p("}")
    rules = {N: gauss_kronrod_half(N) for N in GAUSS_KRONROD_SIZES}
    for fmt in ("f32", "f64"):
        nearest = FMT[fmt][1]
        p("")
        p(f"impl GaussKronrodTables for {fmt} {{")
        for N in GAUSS_KRONROD_SIZES:
            p("    #[rustfmt::skip]")
            p(f"    const GK{N}: &'static [[{fmt}; 4]] = &[")
            for row in rules[N]:
                p("        [" + ", ".join(hex_lit(nearest(v), fmt) for v in row) + "],")
            p("    ];")
        p("}")
    p("")
    return "\n".join(w)


# --- 15. thermite-quadrature: crates/thermite-quadrature/src/tables/patterson.rs ------------
#
# Gauss-Kronrod-Patterson: the 3-point Gauss rule, its Kronrod extension to 7 points, and
# repeated Kronrod extensions of each rule to 15, 31, 63, 127 and 255 points (Patterson
# 1968). Every rule reuses all the nodes before it, so an integrator can step through them
# like tanh-sinh levels; the weights change at every level.

# A second family starts from the 7-point Gauss rule: 7, 15 (G7K15, the usual Gauss-Kronrod
# pair), 31, 63. The adaptive integrator starts every panel on G7K15 and raises it in place.

NESTED_FAMILIES = (
    # (trait, prefix, Gauss start, levels, description)
    ("PattersonTables", "PT", 3, 7, "Patterson's family from the 3-point Gauss rule: 3, 7, 15, 31, 63, 127, 255 points"),
    ("KronrodPattersonTables", "KP", 7, 4, "the family from the 7-point Gauss rule: 7, 15 (G7K15), 31, 63 points"),
)


def nested_rules(gauss_n, count):
    """Nodes (x, 1 - x) by index in order of appearance (x >= 0, centre first), the node
    index where each level starts (and the total), and each level's half weights."""
    with mp.workdps(KRONROD_DPS):
        S, _ = gauss_legendre_full(gauss_n)
        check_exactness(S, interpolatory_weights(S), 2 * gauss_n - 1)
        order = [x for x in S if x >= 0]  # index 0 is the centre
        starts = [0]
        weights = []
        for level in range(count):
            if level > 0:
                new = kronrod_extend(S)
                ext = sorted(S + new)
                check_exactness(ext, interpolatory_weights(ext), 3 * len(S) + 1 + len(S) % 2)
                S = ext
                starts.append(len(order))
                order += [x for x in new if x > 0]
            W = interpolatory_weights(S)
            assert min(W) > 0
            weights.append([exact(W[S.index(x)]) for x in order])
        starts.append(len(order))
        return [(exact(x), exact(1 - x)) for x in order], starts, weights


def end_extrapolation(order, n):
    """For the rule on the first `n` node indices (index 0 the centre, the others +-x), the
    weights giving `p(1)` of the interpolant through its nodes: `[w(f(x_i)), w(f(-x_i))]` by
    index (the centre's second 0), and 0 past `n`. Checked exact on every monomial the
    interpolant reproduces."""
    with mp.workdps(KRONROD_DPS):
        xs = [mp.mpf(0)] + [s * x for x in order[1:n] for s in (1, -1)]
        def lag(i):
            v = mp.mpf(1)
            for j, t in enumerate(xs):
                if j != i:
                    v *= (1 - t) / (xs[i] - t)
            return v
        ls = [lag(i) for i in range(len(xs))]
        for k in range(len(xs)):
            s = mp.fsum(l * t**k for l, t in zip(ls, xs))
            assert abs(s - 1) < mp.mpf(10) ** (-KRONROD_DPS // 2), (k, s)
        rows = [[ls[0], mp.mpf(0)]]
        for i in range(1, n):
            rows.append([ls[2 * i - 1], ls[2 * i]])
        return [[exact(v) for v in r] for r in rows]


def kp_end_rows(order, starts):
    """`KP_EXT` rows: the 15-point (level 1) and 7-point (level 0) interpolants' weights at 1."""
    p15 = end_extrapolation(order, starts[2])
    p7 = end_extrapolation(order, starts[1])
    zero = exact(mp.mpf(0))
    return [p15[i] + (p7[i] if i < starts[1] else [zero, zero]) for i in range(starts[2])]


PATTERSON_DOC = r"""//! Nested Gauss-Kronrod-Patterson rules on `$[-1, 1]$`, for
//! the integrators in [`thermite_quadrature`](crate).
//!
//! Level 0 is a Gauss rule; level `k` extends level `k - 1` by Kronrod's construction,
//! keeping every earlier node and doubling the count (Patterson 1968). A rule extending one of
//! `p` points is exact through degree `$3p + 1$` (`$3p + 2$` for odd `p`). Each family is
//! checked to its full degree when generated, and every weight is positive."""


def gen_special_patterson():
    w = []
    p = w.append
    p(GENERATED)
    p(PATTERSON_DOC)
    rules = {prefix: nested_rules(n, count) for _, prefix, n, count, _ in NESTED_FAMILIES}
    for trait, prefix, _, count, desc in NESTED_FAMILIES:
        _, starts, weights = rules[prefix]
        rows = [0]
        for ws in weights:
            rows.append(rows[-1] + len(ws))
        p("")
        p(f"/// Nested rules, {desc}, for a float format. Nodes are the `x >= 0` half, by index")
        p(f"/// in order of appearance (index 0 the centre); level `k` adds indices")
        p(f"/// `{prefix}_START[k]..{prefix}_START[k + 1]`. Level `k`'s weights cover indices")
        p(f"/// `0..{prefix}_START[k + 1]`, at `{prefix}_W[{prefix}_ROW[k]..{prefix}_ROW[k + 1]]`; the")
        p("/// centre's applies once, the others' to `f(x) + f(-x)`.")
        p(f"pub trait {trait}: Sized + Copy + 'static {{")
        p("    /// Levels tabulated.")
        p(f"    const {prefix}_LEVELS: usize = {count};")
        p("    /// The first node index of each level, and the node count last.")
        p(f"    const {prefix}_START: [usize; {count + 1}] = {starts};")
        p("    /// The nodes `x`.")
        p(f"    const {prefix}_X: &'static [Self];")
        p("    /// Their complements `1 - x`.")
        p(f"    const {prefix}_XC: &'static [Self];")
        p(f"    /// Start of each level's weights in `{prefix}_W`, and their length last.")
        p(f"    const {prefix}_ROW: [usize; {count + 1}] = {rows};")
        p("    /// The weights of every level, flattened.")
        p(f"    const {prefix}_W: &'static [Self];")
        if prefix == "KP":
            p("    /// The interpolants through the G7K15 nodes (degree 14, level 1) and through the G7")
            p("    /// nodes (degree 6, level 0) at the end `x = 1`, by node index `0..KP_START[2]`:")
            p("    /// `p15(1) = sum KP_EXT[0][i] f(x_i) + KP_EXT[1][i] f(-x_i)`, `p7(1)` the same with")
            p("    /// `[2]`, `[3]` (0 past the Gauss nodes; the centre's `[1]`, `[3]` are 0); at `x = -1`")
            p("    /// crosswise. A jump or kink between an end and the outermost node, which no node")
            p("    /// sees, shows as an `f(1) - p(1)` the two degrees agree on.")
            p("    const KP_EXT: [&'static [Self]; 4];")
        p("}")
    for trait, prefix, _, count, _ in NESTED_FAMILIES:
        nodes, starts, weights = rules[prefix]
        for fmt in ("f32", "f64"):
            nearest = FMT[fmt][1]
            p("")
            p(f"impl {trait} for {fmt} {{")
            for name, idx in ((f"{prefix}_X", 0), (f"{prefix}_XC", 1)):
                p("    #[rustfmt::skip]")
                p(f"    const {name}: &'static [{fmt}] = &[")
                for level in range(count):
                    p(f"        // level {level}")
                    for i in range(starts[level], starts[level + 1]):
                        p(f"        {hex_lit(nearest(nodes[i][idx]), fmt)},")
                p("    ];")
            p("    #[rustfmt::skip]")
            p(f"    const {prefix}_W: &'static [{fmt}] = &[")
            for level, ws in enumerate(weights):
                p(f"        // level {level}")
                for v in ws:
                    p(f"        {hex_lit(nearest(v), fmt)},")
            p("    ];")
            if prefix == "KP":
                p("    #[rustfmt::skip]")
                p(f"    const KP_EXT: [&'static [{fmt}]; 4] = [")
                rows = kp_end_rows([x for x, _ in nodes], starts)
                for j in range(4):
                    p("        &[" + ", ".join(hex_lit(nearest(r[j]), fmt) for r in rows) + "],")
                p("    ];")
            p("}")
    p("")
    return "\n".join(w)


# --- 16. thermite-quadrature: src/tables/{exp_sinh, sinh_sinh}.rs -----------------------
#
# Exp-sinh ([0, inf)) and sinh-sinh ((-inf, inf)) nodes, on the tanh-sinh t-grid: level 0 is
# t = 1, 2, ... below T, level L >= 1 the odd multiples of 2^-L below T, stored for t > 0
# (t = 0 is the centre). With u = pi/2 sinh t:
#
#   exp-sinh:   x = e^{+-u},  w = pi/2 cosh t e^{+-u}   (the pair t, -t: x_- = 1/x_+)
#   sinh-sinh:  x = +-sinh u, w = pi/2 cosh t cosh u
#
# T is the integer below Boost's t_max = log(4/pi log(4/pi sqrt(max))), which keeps the
# weights near sqrt(max) (4 for binary32, 6 for binary64; the same T as tanh-sinh), so
# neither x nor w overflows, and x^2 still fits. Below t = T the small exp-sinh node e^{-u}
# stays normal (e^{-317} in binary64, e^{-43} in binary32). Deeper levels are formed at
# runtime from the same formulas.

DOUBLE_EXP_LEVELS = 7
DOUBLE_EXP_T = {"f32": 4, "f64": 6}


def double_exp_ts(T, level):
    if level == 0:
        return [mp.mpf(i) for i in range(1, T)]
    return [mp.mpf(2 * i + 1) / 2**level for i in range(T * 2 ** (level - 1))]


def exp_sinh_rows(T):
    rows = []
    with mp.workdps(60):
        for level in range(DOUBLE_EXP_LEVELS):
            row = []
            for t in double_exp_ts(T, level):
                u = mp.pi / 2 * mp.sinh(t)
                c = mp.pi / 2 * mp.cosh(t)
                xp, xm = mp.exp(u), mp.exp(-u)
                row.append((exact(xp), exact(xm), exact(c * xp), exact(c * xm)))
            rows.append(row)
    return rows


def sinh_sinh_rows(T):
    rows = []
    with mp.workdps(60):
        for level in range(DOUBLE_EXP_LEVELS):
            row = []
            for t in double_exp_ts(T, level):
                u = mp.pi / 2 * mp.sinh(t)
                row.append((exact(mp.sinh(u)), exact(mp.pi / 2 * mp.cosh(t) * mp.cosh(u))))
            rows.append(row)
    return rows


EXP_SINH_DOC = r"""//! Exp-sinh quadrature nodes on `$[0, \infty)$`, for
//! the integrators in [`thermite_quadrature`](crate).
//!
//! `$x = e^{\pm u}$`, `$u = \tfrac{\pi}{2}\sinh t$`, with weight `$w = \tfrac{\pi}{2}\cosh t\, x$`,
//! stored for `t > 0` as the pair `t`, `-t` (the large node `$e^u$` and the small one
//! `$e^{-u}$`); `t = 0` is `x = 1`, `$w = \pi/2$`. Level 0 is `t = 1, 2, \ldots` below
//! [`ES_T_MAX`](ExpSinhTables::ES_T_MAX); level `L >= 1` adds the odd multiples of `$2^{-L}$`."""

SINH_SINH_DOC = r"""//! Sinh-sinh quadrature nodes on `$(-\infty, \infty)$`, for
//! the integrators in [`thermite_quadrature`](crate).
//!
//! `$x = \sinh u$`, `$u = \tfrac{\pi}{2}\sinh t$`, with weight
//! `$w = \tfrac{\pi}{2}\cosh t \cosh u$`, stored for `t > 0` (the rule is symmetric; `t = 0` is
//! `x = 0`, `$w = \pi/2$`). Level 0 is `t = 1, 2, \ldots` below
//! [`SS_T_MAX`](SinhSinhTables::SS_T_MAX); level `L >= 1` adds the odd multiples of `$2^{-L}$`."""


def gen_double_exp(doc, title, trait, prefix, rows_fn, arrays):
    w = []
    p = w.append
    p(GENERATED)
    p(doc)
    p("")
    p(f"/// {title} nodes for a float format, levels `0..{prefix}_LEVELS`, flattened; level `L`")
    p(f"/// is `{prefix}_ROW[L]..{prefix}_ROW[L + 1]`.")
    p(f"pub trait {trait}: Sized + Copy + 'static {{")
    p("    /// Row 0 covers `t = 1, 2, ...` below this; every level stops below it.")
    p(f"    const {prefix}_T_MAX: u32;")
    p("    /// Levels tabulated.")
    p(f"    const {prefix}_LEVELS: usize = {DOUBLE_EXP_LEVELS};")
    p("    /// Start of each level in the flattened arrays, and their length last.")
    p(f"    const {prefix}_ROW: [usize; {DOUBLE_EXP_LEVELS + 1}];")
    for name, desc in arrays:
        p(f"    /// {desc}")
        p(f"    const {prefix}_{name}: &'static [Self];")
    p("}")
    for fmt in ("f32", "f64"):
        nearest = FMT[fmt][1]
        rows = rows_fn(DOUBLE_EXP_T[fmt])
        starts = [0]
        for r in rows:
            starts.append(starts[-1] + len(r))
        p("")
        p(f"impl {trait} for {fmt} {{")
        p(f"    const {prefix}_T_MAX: u32 = {DOUBLE_EXP_T[fmt]};")
        p(f"    const {prefix}_ROW: [usize; {DOUBLE_EXP_LEVELS + 1}] = {starts};")
        for idx, (name, _) in enumerate(arrays):
            p("    #[rustfmt::skip]")
            p(f"    const {prefix}_{name}: &'static [{fmt}] = &[")
            for level, r in enumerate(rows):
                p(f"        // level {level}")
                for node in r:
                    p(f"        {hex_lit(nearest(node[idx]), fmt)},")
            p("    ];")
        p("}")
    p("")
    return "\n".join(w)


def gen_special_exp_sinh():
    arrays = [
        ("XP", "The large nodes `$e^u$`."),
        ("XM", "The small nodes `$e^{-u}$`."),
        ("WP", "The large nodes' weights."),
        ("WM", "The small nodes' weights."),
    ]
    return gen_double_exp(EXP_SINH_DOC, "Exp-sinh", "ExpSinhTables", "ES", exp_sinh_rows, arrays)


def gen_special_sinh_sinh():
    arrays = [("X", "The nodes `$\\sinh u$`."), ("W", "The weights.")]
    return gen_double_exp(SINH_SINH_DOC, "Sinh-sinh", "SinhSinhTables", "SS", sinh_sinh_rows, arrays)


OUTPUTS = [
    ("crates/thermite/src/math/consts/mod.rs", gen_thermite),
    ("crates/thermite/src/math/base_consts.rs", gen_base_consts),
    ("crates/thermite-compensated/src/consts/mod.rs", gen_compensated),
    ("crates/thermite-interval/src/consts/mod.rs", gen_interval_consts),
    ("crates/thermite-interval/src/consts_table.rs", gen_interval_table),
    ("crates/thermite-special/src/tables/bernoulli.rs", gen_special_bernoulli),
    ("crates/thermite-special/src/tables/factorial.rs", gen_special_factorial),
    ("crates/thermite-special/src/tables/polylog.rs", gen_special_polylog),
    ("crates/thermite-compensated/src/consts/bernoulli.rs", gen_compensated_bernoulli),
    ("crates/thermite-curves/src/window/coeffs.rs", gen_special_window_coeffs),
    ("crates/thermite-quadrature/src/tables/gauss_legendre.rs", gen_special_gauss_legendre),
    ("crates/thermite-quadrature/src/tables/tanh_sinh.rs", gen_special_tanh_sinh),
    ("crates/thermite-quadrature/src/tables/gauss_kronrod.rs", gen_special_gauss_kronrod),
    ("crates/thermite-quadrature/src/tables/patterson.rs", gen_special_patterson),
    ("crates/thermite-quadrature/src/tables/exp_sinh.rs", gen_special_exp_sinh),
    ("crates/thermite-quadrature/src/tables/sinh_sinh.rs", gen_special_sinh_sinh),
]


def main():
    check = "--check" in sys.argv[1:]
    stale = []
    for rel, gen in OUTPUTS:
        path = os.path.join(ROOT, rel)
        text = gen()
        old = None
        if os.path.exists(path):
            with open(path, encoding="utf8", newline="") as f:
                old = f.read()
        if check:
            if old != text:
                stale.append(rel)
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf8", newline="\n") as f:
            f.write(text)
        print(f"{'unchanged' if old == text else 'wrote    '} {rel}")
    if check:
        if stale:
            print("stale (re-run gen_consts.py):\n  " + "\n  ".join(stale))
            return 1
        print(f"up to date ({len(CONSTS)} constants)")
    else:
        print(f"{len(CONSTS)} constants")
    return 0


if __name__ == "__main__":
    sys.exit(main())
