//! Squares, a counter-based RNG built on von Neumann's middle square.
//!
//! B. Widynski, "Squares: A Fast Counter-Based RNG", arXiv:2004.06278v7 (2022).
//! [`squares32`] is the paper's 4-round 32-bit generator and [`squares64`] its
//! 5-round 64-bit one, transcribed round for round.
//!
//! Output is a pure function of `(ctr, key)`. [`Squares`] walks consecutive
//! counters with lane `i` at `base + i`, so storing its draws in order gives the
//! scalar stream `ctr = 0, 1, 2, ...` whatever the lane count.
//!
//! # Keys
//!
//! The paper requires keys from its key utility: an irregular bit pattern with
//! the upper 8 hex digits mutually different and the lower 8 likewise. Arbitrary
//! keys (zero, small integers, repeated digits) are outside its tested domain.

use thermite::{prelude::*, register::Lanes, simd::FixedWidthSimd as FWS, vector::MulLowHalvesVector};

use crate::SimdRng;

/// The `u64` vectors Squares runs on.
pub trait SquaresVector: UnsignedIntegerVector<Element = u64> + MulLowHalvesVector {}

impl<V> SquaresVector for V where V: UnsignedIntegerVector<Element = u64> + MulLowHalvesVector {}

// Each paper round is `x = rot32(x*x + c)`. With `l`, `h` the 32-bit halves of
// `x`, `x*x mod 2^64 = l*l + ((l*h) << 33)`, two 32x32->64 products instead of
// the general 64-bit multiply. The rotate is folded into the next square: for
// `s = x*x + c`, `rot32(s)^2 = h*h + ((h*l) << 33)` with `l`, `h` the halves of
// `s`, so the rotated value is never formed.

/// `x*x mod 2^64`.
#[inline(always)]
#[thermite::no_panic]
fn sq<V: SquaresVector>(x: V) -> V {
    x.mul_low_halves(x) + x.mul_low_halves(x.shri::<32>()).shli::<33>()
}

/// `rot32(s)^2 mod 2^64`.
#[inline(always)]
#[thermite::no_panic]
fn rot_sq<V: SquaresVector>(s: V) -> V {
    let h = s.shri::<32>();
    h.mul_low_halves(h) + s.mul_low_halves(h).shli::<33>()
}

/// Rounds 1-3 shared by both generators, returning the unrotated `s` of round 3.
#[inline(always)]
#[thermite::no_panic]
fn rounds3<V: SquaresVector>(y: V, z: V) -> V {
    let s = sq(y) + y;
    let s = rot_sq(s) + z;
    rot_sq(s) + y
}

/// [`squares32`] from the Weyl term `y = ctr * key`.
#[inline(always)]
#[thermite::no_panic]
fn squares32_weyl<V: SquaresVector>(y: V, key: V) -> V {
    let z = y + key;
    (rot_sq(rounds3(y, z)) + z).shri::<32>()
}

/// [`squares64`] from the Weyl term `y = ctr * key`.
#[inline(always)]
#[thermite::no_panic]
fn squares64_weyl<V: SquaresVector>(y: V, key: V) -> V {
    let z = y + key;
    let t = rot_sq(rounds3(y, z)) + z;
    t ^ (rot_sq(t) + y).shri::<32>()
}

/// The paper's 4-round generator. Each lane holds a 32-bit result in its low half.
#[inline(always)]
#[thermite::no_panic]
pub fn squares32<V: SquaresVector>(ctr: V, key: V) -> V {
    squares32_weyl(ctr * key, key)
}

/// The paper's 5-round 64-bit generator.
#[inline(always)]
#[thermite::no_panic]
pub fn squares64<V: SquaresVector>(ctr: V, key: V) -> V {
    squares64_weyl(ctr * key, key)
}

/// A Squares stream over consecutive counters.
///
/// Keeps the Weyl term `ctr * key` rather than the counter, so a draw costs no
/// multiply beyond the squarings: lane `i` starts at `(base + i) * key` and every
/// draw adds `LANES * key`.
#[derive(Debug, Clone, Copy)]
pub struct Squares<V> {
    y: V,
    key: V,
    step: V,
}

#[thermite::no_panic_all]
impl<V: SquaresVector> Squares<V> {
    /// Stream for `key` starting at counter 0.
    #[inline(always)]
    pub fn new(key: u64) -> Self {
        Self::with_counter(V::splat(key), 0)
    }

    /// Stream with per-lane keys, lane `i` starting at counter `base + i`.
    ///
    /// With every lane holding the same key this is the scalar stream from
    /// `base`. With distinct keys each lane draws every `LANES`-th value of its
    /// own key's stream.
    #[inline(always)]
    pub fn with_counter(key: V, base: u64) -> Self {
        Squares {
            y: (V::splat(base) + V::indexed()) * key,
            key,
            step: V::offset() * key,
        }
    }

    /// Next [`squares64`] draw for each lane.
    #[inline(always)]
    pub fn next_u64(&mut self) -> V {
        let r = squares64_weyl(self.y, self.key);
        self.y = self.y + self.step;
        r
    }

    /// Next [`squares32`] draw for each lane, in the low 32 bits.
    ///
    /// Consumes one counter per lane, like [`next_u64`](Self::next_u64).
    #[inline(always)]
    pub fn next_u32(&mut self) -> V {
        let r = squares32_weyl(self.y, self.key);
        self.y = self.y + self.step;
        r
    }
}

#[thermite::no_panic_all]
impl<Width: Lanes, S: FWS<Width>> SimdRng<Width, S> for Squares<Vector<<S as FWS<Width>>::u64xN>> {
    /// Sets per-lane keys and rewinds to counter 0 (see [`Squares::with_counter`]).
    #[inline(always)]
    fn reseed(&mut self, seed: Vector<<S as FWS<Width>>::u64xN>) {
        *self = Squares::with_counter(seed, 0);
    }

    #[inline(always)]
    fn next_u32(&mut self) -> Vector<<S as FWS<Width>>::u32xN> {
        Squares::next_u32(self).cast()
    }

    #[inline(always)]
    fn next_u64(&mut self) -> Vector<<S as FWS<Width>>::u64xN> {
        Squares::next_u64(self)
    }
}
