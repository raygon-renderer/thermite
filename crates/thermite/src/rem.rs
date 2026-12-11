//! Rounding modes for the floating-point remainder,
//! [`FloatRegister::rem_quot`](crate::register::FloatRegister::rem_quot).
//!
//! Every mode computes `r = x - n * y` for an integer quotient `n`, and they differ only
//! in how `x / y` is rounded to get `n`:
//!
//! | Mode | `n` | `r` | Sign of `r` | Matches |
//! |---|---|---|---|---|
//! | [`Trunc`] | toward zero | `[0, \|y\|)` | `x` | C `fmod`, Rust `%` on floats |
//! | [`Nearest`] | nearest, ties to even | `[-\|y\|/2, \|y\|/2]` | either | IEEE 754 / C `remainder`, `remquo` |
//! | [`Floor`] | toward `-inf` | `[0, \|y\|)` | `y` | Python `%`, NumPy `mod` |
//! | [`Euclid`] | so that `r >= 0` | `[0, \|y\|)` | `+`, but see below | Rust `rem_euclid` |
//!
//! `Trunc` and `Nearest` results are always representable, so they are exact. `Floor`
//! and `Euclid` move a negative result up by `|y|`, and `|y| - |r|` is not always
//! representable: it is correctly rounded, and like `rem_euclid` can round up to `|y|`
//! itself when `|r|` is tiny.
//!
//! A zero result carries the sign of `x`, except under `Floor`, where it carries the sign
//! of `y`. `Euclid` follows `rem_euclid`, so `-0.0` stays `-0.0`.

/// The rounding applied to the quotient. See the [module docs](self).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RemRounding {
    Trunc,
    Nearest,
    Floor,
    Euclid,
}

/// Selects a [`RemRounding`] at compile time.
pub trait RemMode {
    const ROUNDING: RemRounding;
}

/// Quotient rounded toward zero: C `fmod`.
pub struct Trunc;

/// Quotient rounded to nearest, ties to even: IEEE 754 `remainder`.
pub struct Nearest;

/// Quotient rounded toward negative infinity: the result takes the sign of `y`.
pub struct Floor;

/// Euclidean division: the result is non-negative, as Rust's `rem_euclid`.
pub struct Euclid;

impl RemMode for Trunc {
    const ROUNDING: RemRounding = RemRounding::Trunc;
}

impl RemMode for Nearest {
    const ROUNDING: RemRounding = RemRounding::Nearest;
}

impl RemMode for Floor {
    const ROUNDING: RemRounding = RemRounding::Floor;
}

impl RemMode for Euclid {
    const ROUNDING: RemRounding = RemRounding::Euclid;
}

/// Number of reduction passes needed to cover quotients below `2^qrange`, for a format
/// with `mantissa_bits` stored mantissa bits and `exp_bits` exponent bits.
///
/// One unscaled pass covers `p = mantissa_bits + 1` bits. Beyond that, each scaled pass
/// removes `p - 2` bits of the exponent gap and a final unscaled pass takes the last
/// `p - 1`. `qrange` is clamped to the format's largest possible quotient,
/// `2 * bias + mantissa_bits` bits, so `u32::MAX` means every input.
pub const fn rem_passes(mantissa_bits: u32, exp_bits: u32, qrange: u32) -> u32 {
    let p = mantissa_bits + 1;
    let bias = (1 << (exp_bits - 1)) - 1;
    let max_range = 2 * bias + mantissa_bits;
    let range = if qrange < max_range { qrange } else { max_range };

    if range <= p {
        1
    } else {
        1 + (range - p + 1).div_ceil(p - 2)
    }
}
