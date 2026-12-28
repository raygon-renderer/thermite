//! Floating-point remainder, `x - n * y` for an integer quotient `n` rounded per
//! [`RemMode`], with the low bits of `n`. See [`rem_quot`].
//!
//! The reduction works on magnitudes. A pass divides, truncates, and takes the exact
//! residual `r - q * y`:
//!
//! - `r` and `q * y` are both multiples of `ulp(y)` and differ by less than `y`, so the
//!   true difference is representable and a single rounding returns it unchanged.
//! - The strict division can round up onto the next integer (never down across one,
//!   since integers below `2^p` are representable), leaving the residual in `(-y, 0)`.
//!   Adding `y` back is exact for the same reason, and the quotient drops by one.
//!
//! A quotient past `2^p` is not an integer a float can hold, so larger ones are reduced
//! against `y * 2^k` first, with `k` chosen so each pass's quotient lands in
//! `[2^(p-3), 2^(p-1))`: exact, one bit of headroom for the rounded division, and
//! `p - 2` bits of the exponent gap removed per pass. `2^k * y` is exact since it only
//! scales up and never past `r`.

use super::*;

use crate::element::{Element, FloatElementWithBits};
use crate::rem::{RemMode, RemRounding, rem_passes};

type SB<R> = <R as FloatRegister>::SignedBits;
type SBMask<R> = <<R as FloatRegister>::SignedBits as CoreRegister>::Mask;

#[inline(always)]
fn to_float_mask<R: FloatRegister>(m: Storage<SBMask<R>>) -> Storage<R::Mask> {
    <R::Mask as CastMaskRegister<SBMask<R>>>::mask_from(m)
}

#[inline(always)]
fn to_int_mask<R: FloatRegister>(m: Storage<R::Mask>) -> Storage<SBMask<R>> {
    <SBMask<R> as CastMaskRegister<R::Mask>>::mask_from(m)
}

/// `2^n` for `n + bias` in `[1, 2 * bias]`.
#[inline(always)]
fn pow2<R: FloatRegister>(n: Storage<SB<R>>, bias: Storage<SB<R>>) -> Storage<R> {
    let m = <R::Element as FloatElementWithBits>::MANTISSA_BITS;
    <R as BitCastRegister<SB<R>>>::from_bits(SB::<R>::shl(SB::<R>::add(n, bias), m))
}

#[inline(always)]
fn sb_const<R: FloatRegister>(v: u32) -> Storage<SB<R>> {
    SB::<R>::splat(Element::from_u16(v as u16))
}

/// One exact pass for `r >= 0`, `y > 0` and a quotient below `2^p`: returns
/// `(r - q * y, q)` with `q = trunc(r / y)`.
///
/// `FUSED` takes the residual as one `nmul_add`, which must then be a real single
/// instruction, otherwise it is Dekker's product and two subtractions. `top` is
/// `2^(bias - 1)`, where the non-FMA arm starts rescaling.
///
/// `RN` rounds the quotient to nearest with a magic-number add instead of truncating,
/// for backends whose `trunc` is a long polyfill. The residual then lands in
/// `[-y/2, y/2]`, still exact, and the same sign fix brings it to `[0, y)`. Only valid
/// for quotients below `2^(p-1)`.
#[inline(always)]
pub fn rem_step<R: FloatRegister, const FUSED: bool, const RN: bool>(
    r: Storage<R>,
    y: Storage<R>,
    top: Storage<R>,
) -> (Storage<R>, Storage<R>) {
    let v = R::two_quot(r, y).0;

    let q = if const { RN } {
        let m = <R::Element as FloatElementWithBits>::MANTISSA_BITS;
        let exp_bits = <R::Element as FloatElementWithBits>::EXP_BITS;
        let one = SB::<R>::ONE;
        let bias = SB::<R>::sub(SB::<R>::shl(one, exp_bits - 1), one);
        let magic = pow2::<R>(sb_const::<R>(m), bias);

        R::two_diff::<false>(R::two_sum::<false>(v, magic).0, magic).0
    } else {
        R::trunc(v)
    };

    // `y = inf` gives `q = 0`, and `0 * inf` would turn the residual NaN. Multiplying by
    // `MAX` there instead leaves `r` exactly, which is `fmod(x, inf) = x`. A NaN or infinite
    // `r` already made `q` NaN, so those stay NaN.
    let ym = R::min(y, R::MAX);

    let d = if const { FUSED } {
        R::nmul_add(q, ym, r)
    } else {
        // `r - p` is exact by Sterbenz: with `q >= 1` the product lies in `[r/2, 2r]`.
        // Dekker's error term overflows for products near `MAX`, so the top lanes run at
        // half scale. At that size `y >= r / 2^p` is far from subnormal and both halvings
        // are exact.
        let big = R::ge(r, top);
        let s = R::blendv(big, R::ONE, R::HALF);

        let (p, e) = R::two_prod::<false>(q, R::mul(ym, s));
        let d = R::two_diff::<false>(R::two_diff::<false>(R::mul(r, s), p).0, e).0;

        R::blendv(big, d, R::add(d, d))
    };

    let over = R::lt(d, R::ZERO);
    let up = R::two_sum::<false>(d, y).0;

    // `d` is never `-0` (an exact cancellation rounds to `+0`), so a negative `d` has its
    // sign bit set and, read as an unsigned integer, is larger than any non-negative float.
    // Among those, integer order is float order. One 32-bit unsigned min then picks the
    // corrected value, where 64-bit lanes have no such min before AVX-512 and use a select.
    let r = if const { size_of::<R::Element>() == 4 } {
        <R as BitCastRegister<R::Bits>>::from_bits(R::Bits::min(
            <R::Bits as BitCastRegister<R>>::from_bits(d),
            <R::Bits as BitCastRegister<R>>::from_bits(up),
        ))
    } else {
        R::blendv(over, d, up)
    };

    (r, R::blendv(over, q, R::sub(q, R::ONE)))
}

/// The low `n` bits of `q * 2^k` as an integer, for an integer-valued `0 <= q < 2^p` and
/// `0 <= k <= n`.
///
/// `q mod 2^n` is formed in the float domain, where every step is exact on integers
/// below `2^p`, then read out of the mantissa by adding `2^m`. Callers clamp `k` at `n`:
/// a larger shift contributes nothing, and the final mask clears what `n` moves in.
#[inline(always)]
fn low_bits<R: FloatRegister>(
    q: Storage<R>,
    k: Storage<SB<R>>,
    n: Storage<SB<R>>,
    mask: Storage<SB<R>>,
    bias: Storage<SB<R>>,
) -> Storage<SB<R>> {
    let m = <R::Element as FloatElementWithBits>::MANTISSA_BITS;

    let t = R::two_diff::<false>(
        q,
        R::mul(
            R::trunc(R::mul(q, pow2::<R>(SB::<R>::neg(n), bias))),
            pow2::<R>(n, bias),
        ),
    )
    .0;

    let t = SB::<R>::bitand(
        <SB<R> as BitCastRegister<R>>::from_bits(R::add(t, pow2::<R>(sb_const::<R>(m), bias))),
        mask,
    );

    SB::<R>::shlv(
        t,
        <<SB<R> as Register>::Unsigned as BitCastRegister<SB<R>>>::from_bits(k),
    )
}

/// Quotient bits a kernel must track: `QBITS`, or 1 for `Nearest`, which breaks ties on
/// the quotient's parity whether or not the caller wants the bits.
pub const fn rem_nbits<R: FloatRegister, M: RemMode, const QBITS: u32>() -> u32 {
    let qbits = rem_qbits::<R, QBITS>();
    if qbits == 0 && matches!(M::ROUNDING, RemRounding::Nearest) {
        1
    } else {
        qbits
    }
}

/// Quotient bits a caller gets: `QBITS`, clamped to the mantissa width, past which the
/// float-domain tracking could not hold them. Clamping rather than rejecting lets
/// element-generic code ask for "all of them" with one constant.
pub const fn rem_qbits<R: FloatRegister, const QBITS: u32>() -> u32 {
    let m = <R::Element as FloatElementWithBits>::MANTISSA_BITS;
    if QBITS < m { QBITS } else { m }
}

/// Operands and lane masks shared by every reduction, from [`rem_setup`].
pub struct RemSetup<R: FloatRegister> {
    pub ax: Storage<R>,
    pub ay: Storage<R>,
}

/// Magnitudes for [`rem_quot`]; a reduction starts from `r = |x|` over `y = |y|`.
///
/// Special inputs need no masking on the way in: an infinite `x`, a zero `y` or a NaN
/// already produces NaN through the division and residual of any pass (`inf / y`,
/// `r / 0`, `inf - inf`), and a reduction must keep NaN lanes NaN. `y = inf`, whose
/// residual would form `0 * inf`, is handled inside [`rem_step`].
#[inline(always)]
pub fn rem_setup<R: FloatRegister>(x: Storage<R>, y: Storage<R>) -> RemSetup<R> {
    RemSetup {
        ax: R::abs(x),
        ay: R::abs(y),
    }
}

/// `v` with the sign of `s`, for a `v` whose sign bit is clear: one OR, where a copysign
/// also has to clear `v`'s.
#[inline(always)]
fn with_sign_of<R: FloatRegister>(v: Storage<R>, s: Storage<R>) -> Storage<R> {
    R::bitor(v, R::signed_zero(s))
}

/// The portable reduction: `r mod y` in `[0, y)` for `r >= 0`, `y > 0`, correct while
/// `r / y < 2^QRANGE`, and the low [`rem_nbits`] bits of the truncated quotient,
/// unmasked (only those bits are meaningful). `FUSED` and `RN` as in [`rem_step`].
#[inline(always)]
pub fn rem_reduce<
    R: FloatRegister,
    M: RemMode,
    const QBITS: u32,
    const QRANGE: u32,
    const FUSED: bool,
    const RN: bool,
>(
    mut r: Storage<R>,
    y: Storage<R>,
) -> (Storage<R>, Storage<SB<R>>) {
    let m = <R::Element as FloatElementWithBits>::MANTISSA_BITS;
    let exp_bits = <R::Element as FloatElementWithBits>::EXP_BITS;

    let passes = const {
        let m = <R::Element as FloatElementWithBits>::MANTISSA_BITS;
        let passes = rem_passes(m, <R::Element as FloatElementWithBits>::EXP_BITS, QRANGE);

        // A lone unscaled pass promises quotients up to `2^p`, past the `2^(p-1)` the
        // round-to-nearest quotient handles, and scaled passes stay below it.
        if RN && passes == 1 && QRANGE > m { 2 } else { passes }
    };
    let nbits = const { rem_nbits::<R, M, QBITS>() };

    let one = SB::<R>::ONE;
    let bias = SB::<R>::sub(SB::<R>::shl(one, exp_bits - 1), one);
    let n = sb_const::<R>(nbits);
    let qmask = SB::<R>::sub(SB::<R>::shl(one, nbits), one);

    let top = pow2::<R>(SB::<R>::sub(bias, one), bias);

    let mut qn = SB::<R>::ZERO;

    if passes == 1 {
        let (r1, q1) = rem_step::<R, FUSED, RN>(r, y, top);

        if nbits > 0 {
            qn = low_bits::<R>(q1, SB::<R>::ZERO, n, qmask, bias);
        }

        return (r1, qn);
    }

    // Exponent bookkeeping stays in the float domain, where min/max are single
    // instructions on every backend, while 64-bit integer min/max are emulated on AVX2, SSE and
    // NEON. A float's exponent reads as a small integer-valued float through `2^m`'s
    // mantissa, and `2^k` is `2^m + bias + k` shifted up by `m` (see `float_exp` and
    // `float_pow2`).
    let two_m = pow2::<R>(sb_const::<R>(m), bias);
    let bias_f = R::splat(Element::from_u16(((1u32 << (exp_bits - 1)) - 1) as u16));
    let base = R::add(two_m, bias_f);

    // `k = e(r) - e(y) - p + 2`, with `e(y)` exact for subnormal `y`: those are scaled by
    // `2^p` into the normal range and the exponent corrected. A subnormal `r` reads as
    // `-bias`, which lands `k` at or below zero, where it clamps.
    let p = R::splat(Element::from_u16((m + 1) as u16));
    let y_sub = R::lt(y, R::MIN_POSITIVE);
    let yn = R::blendv(y_sub, y, R::mul(y, float_pow2::<R>(p, base)));
    let e_y = R::sub(float_exp::<R>(yn, two_m, base), R::blendv(y_sub, R::ZERO, p));
    let k_offset = R::add(e_y, R::splat(Element::from_u16((m - 1) as u16)));

    // Past `2^QRANGE` a lane's `k` is clamped rather than trusted, and its result is
    // unspecified. When the whole range fits under `bias`, `2^k` is one power of two.
    let one_factor = const {
        let m = <R::Element as FloatElementWithBits>::MANTISSA_BITS;
        let e = <R::Element as FloatElementWithBits>::EXP_BITS;
        let bias = (1u32 << (e - 1)) - 1;
        let max_range = 2 * bias + m;
        let range = if QRANGE < max_range { QRANGE } else { max_range };
        range <= bias + m
    };

    let n_f = R::splat(Element::from_u16(nbits as u16));
    let chunk = R::splat(Element::from_u16((m - 1) as u16));

    // The scale schedule: pass `j` reduces against `y * 2^k_j` with `k_j = k_0 - j(p-2)`,
    // clamped at zero. A pass leaves `r < y * 2^k_j`, so the next quotient is below
    // `2^(p-2)` however far `r` actually fell, and no pass waits on the previous one's
    // exponent. The pass count is the same worst-case bound `rem_passes` gives.
    let mut k = R::max(R::sub(float_exp::<R>(r, two_m, base), k_offset), R::ZERO);

    let mut i = 0;
    while i < passes {
        // The first pass almost always has work. After it, skip once every lane is done.
        if i > 0 && !R::Mask::any(R::ge(r, y)) {
            break;
        }

        let ys = if one_factor {
            R::mul(y, float_pow2::<R>(R::min(k, bias_f), base))
        } else {
            // `k` reaches `2 * bias`, past the largest power of two, so it goes in as two
            // factors. The second multiply is spelled strict so the two cannot fold into
            // one overflowing constant.
            let k1 = R::min(k, bias_f);
            let k2 = R::sub(k, k1);
            R::two_prod::<false>(R::mul(y, float_pow2::<R>(k1, base)), float_pow2::<R>(k2, base)).0
        };

        let (r1, q1) = rem_step::<R, FUSED, RN>(r, ys, top);
        r = r1;

        if nbits > 0 {
            // `min(k, n)` as an integer: `2^m + k` differs from `2^m` by `k` in its bits.
            let kc = R::add(R::min(k, n_f), two_m);
            let kc = SB::<R>::sub(
                <SB<R> as BitCastRegister<R>>::from_bits(kc),
                <SB<R> as BitCastRegister<R>>::from_bits(two_m),
            );
            qn = SB::<R>::add(qn, low_bits::<R>(q1, kc, n, qmask, bias));
        }

        k = R::max(R::sub(k, chunk), R::ZERO);
        i += 1;
    }

    (r, qn)
}

/// `floor(log2(v))` as an integer-valued float, for `v >= 0`: the exponent field read
/// through `2^m`'s mantissa (`base = 2^m + bias`). A zero or subnormal reads `-bias`.
#[inline(always)]
fn float_exp<R: FloatRegister>(v: Storage<R>, two_m: Storage<R>, base: Storage<R>) -> Storage<R> {
    let m = <R::Element as FloatElementWithBits>::MANTISSA_BITS;
    let field = R::Bits::shr(<R::Bits as BitCastRegister<R>>::from_bits(v), m);
    let merged = R::Bits::bitor(field, <R::Bits as BitCastRegister<R>>::from_bits(two_m));

    R::sub(<R as BitCastRegister<R::Bits>>::from_bits(merged), base)
}

/// `2^k` for an integer-valued float `0 <= k <= bias`: `base + k = 2^m + bias + k` holds
/// `bias + k` in its low mantissa bits, and shifting it up by `m` moves that into the
/// exponent field.
#[inline(always)]
fn float_pow2<R: FloatRegister>(k: Storage<R>, base: Storage<R>) -> Storage<R> {
    let m = <R::Element as FloatElementWithBits>::MANTISSA_BITS;
    let bits = <R::Bits as BitCastRegister<R>>::from_bits(R::add(k, base));

    <R as BitCastRegister<R::Bits>>::from_bits(R::Bits::shl(bits, m))
}

/// Applies the rounding mode `M` to a reduced `r` in `[0, |y|)` and its quotient bits
/// `qn` (as [`rem_reduce`] returns them), and restores signs and special values.
#[inline(always)]
pub fn rem_finish<R: FloatRegister, M: RemMode, const QBITS: u32>(
    x: Storage<R>,
    y: Storage<R>,
    s: &RemSetup<R>,
    r: Storage<R>,
    mut qn: Storage<SB<R>>,
) -> (Storage<R>, Storage<SB<R>>) {
    let one = SB::<R>::ONE;

    let x_neg = to_float_mask::<R>(SB::<R>::lt(<SB<R> as BitCastRegister<R>>::from_bits(x), SB::<R>::ZERO));
    let signs_differ = to_float_mask::<R>(SB::<R>::lt(
        <SB<R> as BitCastRegister<R>>::from_bits(R::bitxor(x, y)),
        SB::<R>::ZERO,
    ));

    let nonzero = R::gt(r, R::ZERO);

    // Lanes whose quotient magnitude grows by one, and the signed result.
    let (bump, out) = if const { matches!(M::ROUNDING, RemRounding::Trunc) } {
        (R::Mask::FALSY, with_sign_of::<R>(r, x))
    } else if const { matches!(M::ROUNDING, RemRounding::Nearest) } {
        // `|y| - r` is exact (Sterbenz once `r >= |y|/2`, where it matters), and
        // comparing against it avoids forming `2r`, which overflows near `MAX`.
        let half = R::sub(s.ay, r);
        let odd = to_float_mask::<R>(SB::<R>::eq(SB::<R>::bitand(qn, one), one));
        let up = R::Mask::bitor(R::gt(r, half), R::Mask::bitand(R::eq(r, half), odd));

        // `r - |y| = -half`; a zero result keeps the sign of `x`
        (up, R::mul_sign(R::blendv(up, r, R::neg(half)), x))
    } else if const { matches!(M::ROUNDING, RemRounding::Floor) } {
        let wrap = R::Mask::bitand(nonzero, signs_differ);
        (wrap, with_sign_of::<R>(R::blendv(wrap, r, R::sub(s.ay, r)), y))
    } else {
        // RemRounding::Euclid
        let wrap = R::Mask::bitand(nonzero, x_neg);
        (wrap, R::blendv(wrap, with_sign_of::<R>(r, x), R::sub(s.ay, r)))
    };

    let qbits = const { rem_qbits::<R, QBITS>() };

    if const { rem_qbits::<R, QBITS>() == 0 } {
        return (out, SB::<R>::ZERO);
    }

    let qmask = SB::<R>::sub(SB::<R>::shl(one, qbits), one);

    // Where `|x| < |y|` the quotient is 0 (or the wrap's 1 below), and NaN lanes report 0,
    // a `y = inf` or NaN lane may have tracked garbage bits on the way.
    let pass = R::lt(s.ax, s.ay);
    qn = SB::<R>::blendv(to_int_mask::<R>(pass), qn, SB::<R>::ZERO);
    qn = SB::<R>::add(qn, SB::<R>::blendv(to_int_mask::<R>(bump), SB::<R>::ZERO, one));
    qn = SB::<R>::bitand(qn, qmask);
    qn = SB::<R>::blendv(to_int_mask::<R>(signs_differ), qn, SB::<R>::neg(qn));
    qn = SB::<R>::blendv(to_int_mask::<R>(R::is_nan(out)), qn, SB::<R>::ZERO);

    (out, qn)
}

/// `x - n * y` for the integer `n` that rounds `x / y` per `M`, with the low `QBITS` bits
/// of `n`.
///
/// Correct for every input whose quotient is below `2^QRANGE` (`u32::MAX` for all of
/// them), using [`rem_passes`] passes. Larger quotients give an unspecified
/// value, infinity and NaN included. `Trunc` and `Nearest` are exact, `Floor` and `Euclid` correctly rounded (see
/// [`crate::rem`]).
///
/// The quotient comes back as C's `remquo` has it: the sign of `x / y` and magnitude
/// congruent to `|n|` mod `2^QBITS`. `QBITS = 0` compiles its tracking out and returns
/// zero. Past the mantissa width it clamps (see [`rem_qbits`]).
///
/// An infinite `x`, a zero `y` or a NaN give NaN and a zero quotient. An infinite `y`
/// gives `x`, or under `Floor`/`Euclid` an infinity where the result would wrap.
///
/// Built from [`rem_setup`], [`rem_reduce`] and [`rem_finish`]. A backend with a better
/// reduction replaces only the middle one.
#[inline(always)]
pub fn rem_quot<R: FloatRegister, M: RemMode, const QBITS: u32, const QRANGE: u32>(
    x: Storage<R>,
    y: Storage<R>,
) -> (Storage<R>, Storage<SB<R>>) {
    if const { matches!(R::HAS_NATIVE_FMA, tribool::True) } {
        rem_quot_with::<R, M, QBITS, QRANGE, true, false>(x, y)
    } else {
        rem_quot_with::<R, M, QBITS, QRANGE, false, false>(x, y)
    }
}

/// [`rem_quot`] with the step's form chosen by the caller (see [`rem_step`]): `FUSED`
/// needs `nmul_add` to be a single fused instruction, `RN` suits a backend whose
/// `trunc` is slow. For backends that know better than `HAS_NATIVE_FMA`, or only know at
/// run time.
#[inline(always)]
pub fn rem_quot_with<
    R: FloatRegister,
    M: RemMode,
    const QBITS: u32,
    const QRANGE: u32,
    const FUSED: bool,
    const RN: bool,
>(
    x: Storage<R>,
    y: Storage<R>,
) -> (Storage<R>, Storage<SB<R>>) {
    let s = rem_setup::<R>(x, y);
    let (r, qn) = rem_reduce::<R, M, QBITS, QRANGE, FUSED, RN>(s.ax, s.ay);
    rem_finish::<R, M, QBITS>(x, y, &s, r, qn)
}

/// [`rem_quot`] for f32 with the reduction carried out in f64, see
/// [`rem_reduce_widened`].
#[inline(always)]
pub fn rem_quot_widened<R, M: RemMode, const QBITS: u32, const QRANGE: u32>(
    x: Storage<R>,
    y: Storage<R>,
) -> (Storage<R>, Storage<SB<R>>)
where
    R: FloatRegister<Element = f32>,
    R::ExtendedPrecision: FloatRegister<Element = f64>,
{
    let s = rem_setup::<R>(x, y);
    let (r, qn) = rem_reduce_widened::<R, M, QBITS, QRANGE>(s.ax, s.ay);
    rem_finish::<R, M, QBITS>(x, y, &s, r, qn)
}

// --- f32 in f64 ---------------------------------------------------------------------

type W<R> = <R as FloatRegister>::ExtendedPrecision;
type WB<R> = <<R as FloatRegister>::ExtendedPrecision as FloatRegister>::Bits;

/// Quotient bits per scaled pass of [`rem_reduce_widened`]. Keeping each quotient below
/// `2^29` keeps `q * y` within f64's 53 bits for a 24-bit `y`, so it is exact unfused.
const WIDE_CHUNK: u32 = 27;

/// Pass count for [`rem_reduce_widened`], as [`rem_passes`]: one pass covers quotients
/// below `2^29`, each scaled pass takes [`WIDE_CHUNK`] bits of the exponent gap.
pub const fn rem_passes_widened(qrange: u32) -> u32 {
    let max_range = 2 * 127 + 23;
    let range = if qrange < max_range { qrange } else { max_range };

    if range <= WIDE_CHUNK + 2 {
        1
    } else {
        1 + (range - WIDE_CHUNK - 1).div_ceil(WIDE_CHUNK)
    }
}

/// `2^k` for an integer-valued f64 `0 <= k <= 1023`, built from bits: `2^52 + 1023 + k`
/// carries `k + 1023` in its low mantissa bits, and shifting it up by 52 lands that in
/// the exponent field.
#[inline(always)]
fn wide_pow2<R: FloatRegister>(k: Storage<W<R>>) -> Storage<W<R>>
where
    R::ExtendedPrecision: FloatRegister<Element = f64>,
{
    let base = W::<R>::splat(4503599627371519.0); // 2^52 + 1023
    let bits = <WB<R> as BitCastRegister<W<R>>>::from_bits(W::<R>::add(k, base));
    <W<R> as BitCastRegister<WB<R>>>::from_bits(WB::<R>::shl(bits, 52))
}

/// `floor(log2(v))` as an f64, for a normal `v >= 0`: the exponent field read through
/// `2^52`'s mantissa. Every f32 is normal in f64; zero reads `-1023`.
#[inline(always)]
fn wide_exp<R: FloatRegister>(v: Storage<W<R>>) -> Storage<W<R>>
where
    R::ExtendedPrecision: FloatRegister<Element = f64>,
{
    let two52 = W::<R>::splat(4503599627370496.0);
    let field = WB::<R>::shr(<WB<R> as BitCastRegister<W<R>>>::from_bits(v), 52);
    let merged = WB::<R>::bitor(field, <WB<R> as BitCastRegister<W<R>>>::from_bits(two52));

    W::<R>::sub(
        <W<R> as BitCastRegister<WB<R>>>::from_bits(merged),
        W::<R>::splat(4503599627371519.0),
    )
}

/// `v mod 2^n` for an integer-valued `0 <= v < 2^52`, exactly: the floor comes from a
/// magic-number round, corrected down where it rounded up.
#[inline(always)]
fn wide_mod_pow2<R: FloatRegister>(v: Storage<W<R>>, n: u32) -> Storage<W<R>>
where
    R::ExtendedPrecision: FloatRegister<Element = f64>,
{
    let magic = W::<R>::splat(4503599627370496.0);
    let scale = W::<R>::splat((1u64 << n) as f64);
    let inv = W::<R>::splat(1.0 / (1u64 << n) as f64);

    let u = W::<R>::mul(v, inv);
    let t = W::<R>::sub(W::<R>::add(u, magic), magic);
    let t = W::<R>::blendv(W::<R>::gt(t, u), t, W::<R>::sub(t, W::<R>::ONE));

    W::<R>::sub(v, W::<R>::mul(t, scale))
}

/// One pass in f64 for f32-valued `r >= 0`, `y > 0` and a quotient at most `2^29`:
/// `q` rounded to nearest by a magic add, `r - q * y` exact unfused (at most 29 + 24
/// bits), then the usual sign fix.
#[inline(always)]
fn wide_step<R: FloatRegister>(r: Storage<W<R>>, y: Storage<W<R>>) -> (Storage<W<R>>, Storage<W<R>>)
where
    R::ExtendedPrecision: FloatRegister<Element = f64>,
{
    let magic = W::<R>::splat(4503599627370496.0);
    let q = W::<R>::sub(W::<R>::add(W::<R>::div(r, y), magic), magic);

    // `y = inf`: `q = 0`, and `MAX` in place of `inf` keeps `r` rather than `0 * inf = NaN`
    let d = W::<R>::sub(r, W::<R>::mul(q, W::<R>::min(y, W::<R>::MAX)));

    let over = W::<R>::lt(d, W::<R>::ZERO);

    (
        W::<R>::blendv(over, d, W::<R>::add(d, y)),
        W::<R>::blendv(over, q, W::<R>::sub(q, W::<R>::ONE)),
    )
}

/// [`rem_reduce`] for f32 with every pass in f64, for backends without a fused
/// multiply-add.
///
/// f64 holds a 29-bit quotient times a 24-bit divisor exactly, so the residual needs no
/// Dekker product. Every f32, subnormals included, is normal in f64, so exponents read
/// straight off the field, and the whole f32 exponent range fits one f64 power of two,
/// so scaling is one multiply. Operands convert once on the way in and once on the way
/// out, exactly: the result is an f32-grid value below `y`.
///
/// Callers must be on a backend where the f64 `add`/`sub`/`mul` are strict (the magic
/// round and the exact residual rely on it).
#[inline(always)]
pub fn rem_reduce_widened<R, M: RemMode, const QBITS: u32, const QRANGE: u32>(
    r: Storage<R>,
    y: Storage<R>,
) -> (Storage<R>, Storage<SB<R>>)
where
    R: FloatRegister<Element = f32>,
    R::ExtendedPrecision: FloatRegister<Element = f64>,
{
    let passes = const { rem_passes_widened(QRANGE) };
    let nbits = const { rem_nbits::<R, M, QBITS>() };

    let mut rw = <W<R> as CastRegister<R>>::cast_from(r);
    let yw = <W<R> as CastRegister<R>>::cast_from(y);

    // Quotient bits mod 2^n, carried as an exact float below 2^23.
    let mut acc = W::<R>::ZERO;

    if passes == 1 {
        let (r1, q1) = wide_step::<R>(rw, yw);
        rw = r1;

        if nbits > 0 {
            acc = wide_mod_pow2::<R>(q1, nbits);
        }
    } else {
        // `k_0 = e(r) - e(y) - 27`, then the same scale schedule as `rem_reduce`: 27 less
        // each pass, clamped at zero, so no pass reads the previous one's exponent.
        let k_offset = W::<R>::add(wide_exp::<R>(yw), W::<R>::splat(WIDE_CHUNK as f64));
        let chunk = W::<R>::splat(WIDE_CHUNK as f64);
        let n = W::<R>::splat(nbits as f64);

        let mut k = W::<R>::max(W::<R>::sub(wide_exp::<R>(rw), k_offset), W::<R>::ZERO);

        let mut i = 0;
        while i < passes {
            if i > 0 && !<W<R> as CoreRegister>::Mask::any(W::<R>::ge(rw, yw)) {
                break;
            }

            let ys = W::<R>::mul(yw, wide_pow2::<R>(k));

            let (r1, q1) = wide_step::<R>(rw, ys);
            rw = r1;

            if nbits > 0 {
                // `(q mod 2^n) * 2^min(k, n)` stays below 2^46. Reduce it and the sum.
                let t = W::<R>::mul(wide_mod_pow2::<R>(q1, nbits), wide_pow2::<R>(W::<R>::min(k, n)));
                acc = wide_mod_pow2::<R>(W::<R>::add(acc, wide_mod_pow2::<R>(t, nbits)), nbits);
            }

            k = W::<R>::max(W::<R>::sub(k, chunk), W::<R>::ZERO);
            i += 1;
        }
    }

    let r = <R as CastRegister<W<R>>>::cast_from(rw);

    if nbits == 0 {
        return (r, SB::<R>::ZERO);
    }

    // `acc < 2^23` is exact in f32, so read its bits out as the portable path does.
    let exp_bits = <R::Element as FloatElementWithBits>::EXP_BITS;
    let one = SB::<R>::ONE;
    let bias = SB::<R>::sub(SB::<R>::shl(one, exp_bits - 1), one);
    let qmask = SB::<R>::sub(SB::<R>::shl(one, nbits), one);
    let qn = low_bits::<R>(
        <R as CastRegister<W<R>>>::cast_from(acc),
        SB::<R>::ZERO,
        sb_const::<R>(nbits),
        qmask,
        bias,
    );

    (r, qn)
}
