use super::*;

/// High-end clamp for an unsigned saturating narrow that truncates afterwards:
/// `value | (value > hi)`. Out-of-range lanes become all-ones, whose low bits
/// are exactly `hi` when `hi = 2^k - 1`, and in-range lanes pass through. Two or
/// three ops where the register's `min` is emulated (64-bit lanes before
/// AVX-512, 32-bit lanes on SSE2), and it skips the no-op `max(x, 0)`.
#[inline(always)]
pub fn saturate_low_bits<R: PartialOrdRegister<Mask = R> + BitwiseRegister>(
    value: Storage<R>,
    hi: Storage<R>,
) -> Storage<R> {
    R::bitor(value, R::gt(value, hi))
}

/// Prepares 64-bit integer lanes for an `int -> f64 -> f32` conversion so it
/// rounds once, like `x as f32`. Routing through f64 directly double-rounds:
/// `2^60 + 2^36 + 1` lands on an exact f32 tie in f64 and then goes to `2^60`.
///
/// Lanes wider than 53 bits are rounded to odd at bit 11: bits 12 and up are kept,
/// and the low 12 bits become `0x800` if any were set. The result is a multiple of
/// 2^11 below 2^64, so the f64 leg is exact. It stays strictly between the same two
/// multiples of 2^12 as the input, and every f32 midpoint at `|x| >= 2^53` is a
/// multiple of 2^12, so the f32 rounding is unchanged. Narrower lanes convert
/// exactly already and pass through.
#[inline(always)]
pub fn int64_round_to_odd_for_f32<R: IntegerRegister>(x: Storage<R>) -> Storage<R> {
    use num_traits::{Bounded, NumCast, Zero};

    let c = |v: u64| -> R::Element { <R::Element as NumCast>::from(v).unwrap() };

    let low = R::splat(c(0xFFF));
    let no_sticky = R::eq(R::bitand(x, low), R::ZERO);

    // Fits in 53 bits: |x| < 2^53 (signed), x < 2^53 (unsigned).
    let small = if <R::Element as Bounded>::min_value() < R::Element::zero() {
        let biased = R::add(x, R::splat(c(1 << 53)));
        R::eq(R::bitand(biased, R::splat(!c((1 << 54) - 1))), R::ZERO)
    } else {
        R::eq(R::bitand(x, R::splat(!c((1 << 53) - 1))), R::ZERO)
    };

    let odd = R::bitor(R::bitandnot(x, low), R::splat(c(0x800)));
    let keep = <R::Mask as BitwiseRegister>::bitor(small, no_sticky);

    R::blendv(keep, odd, x)
}

/// Only works for inputs in the range: [-2^51, 2^51]
#[inline(always)]
pub fn convert_pd_epi64_limited<R: FloatRegister<Element = f64>>(x: Storage<R>) -> Storage<R::SignedBits> {
    // https://stackoverflow.com/a/41148578/2083075
    //
    // Adding 1.5 * 2^52 places the integer in the low 52 bits of the mantissa, biased
    // by 2^51: bits(x + m) == bits(m) + x for x in [-2^51, 2^51]. The unbias is
    // therefore an integer SUBTRACT, not an xor. Xor only cancels the bias when it
    // does not borrow out of bit 51, i.e. only for x >= 0. With xor, x = -2 comes back
    // as 2^52 - 2, which gives wasm `powf` a bogus exponent and makes it overflow.
    let m = R::splat(0x0018000000000000u64 as i64 as f64);

    <R::SignedBits as NumericRegister>::sub(
        <R::SignedBits as BitCastRegister<R>>::from_bits(R::add(x, m)),
        <R::SignedBits as BitCastRegister<R>>::from_bits(m),
    )
}

/// Only works for inputs in the range: [0, 2^52)
#[inline(always)]
pub fn convert_pd_epu64_limited<R: FloatRegister<Element = f64>>(x: Storage<R>) -> Storage<R::Bits> {
    // https://stackoverflow.com/a/41148578/2083075
    let m = R::splat(0x0010000000000000u64 as i64 as f64);
    <R::Bits as BitCastRegister<R>>::from_bits(R::bitxor(R::add(x, m), m))
}

/// Only works for inputs in the range: [-2^51, 2^51]
#[inline(always)]
pub fn convert_epi64_pd_limited<R: FloatRegister<Element = f64>>(mut x: Storage<R::SignedBits>) -> Storage<R> {
    // https://stackoverflow.com/a/41223013/2083075
    let m = R::splat(0x0018000000000000u64 as i64 as f64);

    // _mm_add_epi64(x, _mm_castpd_si128(m))
    x = <R::SignedBits as NumericRegister>::add(x, <R::SignedBits as BitCastRegister<R>>::from_bits(m));

    R::sub(<R as BitCastRegister<R::SignedBits>>::from_bits(x), m) // _mm_sub_pd(_mm_castsi128_pd(...), m)
}

/// Only works for inputs in the range: [0, 2^52)
#[inline(always)]
pub fn convert_epu64_pd_limited<R: FloatRegister<Element = f64>>(mut x: Storage<R::Bits>) -> Storage<R> {
    // https://stackoverflow.com/a/41223013/2083075
    let m = R::splat(0x0010000000000000u64 as i64 as f64);

    // _mm_or_si128(x, _mm_castpd_si128(m))
    x = <R::Bits as BitwiseRegister>::bitor(x, <R::Bits as BitCastRegister<R>>::from_bits(m));

    R::sub(<R as BitCastRegister<R::Bits>>::from_bits(x), m) // _mm_sub_pd(_mm_castsi128_pd(...), m)
}
