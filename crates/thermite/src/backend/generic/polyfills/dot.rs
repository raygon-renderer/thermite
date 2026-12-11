//! Portable widening dot-product-accumulate ([`DotAddRegister`]) in register ops.
//!
//! Everything runs on the accumulator's unsigned view `AU`: both operands arrive
//! reinterpreted as `AU` lanes (same total width), each group position is extracted and
//! extended per signedness, and `mul_low_halves` multiplies at accumulator width. The
//! products are exact, and only the final add wraps or saturates.

use crate::register::*;

/// `acc + sum_j a_j * b_j` over groups of `AW / W` operand fields per `AU` lane.
///
/// `W` is the operand width in bits, `SA`/`SB` the operands' signedness. The accumulator
/// is signed iff either operand is. `acc` and the result are its bits as `AU`.
#[inline(always)]
pub fn dot_add_bits<AU, const W: u32, const SA: bool, const SB: bool, const SAT: bool>(
    a: Storage<AU>,
    b: Storage<AU>,
    acc: Storage<AU>,
) -> Storage<AU>
where
    AU: UnsignedIntegerRegister<Element: From<u32>>,
    AU::Signed: BitCastRegister<AU>,
{
    let mask = AU::splat((u32::MAX >> (32 - W)).into());

    if const { 4 * W as usize == 8 * core::mem::size_of::<AU::Element>() } {
        let p0 = mul_fields::<AU, SA, SB>(field::<AU, W, SA>(a, 0, mask), field::<AU, W, SB>(b, 0, mask));
        let p1 = mul_fields::<AU, SA, SB>(field::<AU, W, SA>(a, 1, mask), field::<AU, W, SB>(b, 1, mask));
        let p2 = mul_fields::<AU, SA, SB>(field::<AU, W, SA>(a, 2, mask), field::<AU, W, SB>(b, 2, mask));
        let p3 = mul_fields::<AU, SA, SB>(field::<AU, W, SA>(a, 3, mask), field::<AU, W, SB>(b, 3, mask));

        // Four products of `W`-bit operands fit the accumulator exactly.
        let sum = AU::add(AU::add(p0, p1), AU::add(p2, p3));
        if const { !SAT } {
            AU::add(acc, sum)
        } else if const { SA || SB } {
            from_signed::<AU>(<AU::Signed>::saturating_add(to_signed::<AU>(acc), to_signed::<AU>(sum)))
        } else {
            AU::saturating_add(acc, sum)
        }
    } else {
        // Two fields per lane: `mul_low_halves` reads the low field directly.
        let (a1, b1) = (AU::shr(a, W), AU::shr(b, W));
        let mut p0 = mul_fields::<AU, SA, SB>(a, b);
        let mut p1 = mul_fields::<AU, SA, SB>(a1, b1);

        // A signed product treats an unsigned operand `x` as `x - 2^W h_x`, so add back
        // `2^W h_x y` (mod 2^AW, so only `y`'s low field matters). Exact: the mixed
        // products fit the signed accumulator.
        if const { SA != SB } {
            let (u, s) = if SA { (b, a) } else { (a, b) };
            let zero = AU::splat(0.into());
            // Field 0's top bit moved to the lane's sign bit. Field 1's already is.
            p0 = AU::add(p0, AU::blendv_msb(AU::shl(u, W), zero, AU::shl(s, W)));
            p1 = AU::add(p1, AU::blendv_msb(u, zero, AU::bitandnot(s, mask)));
        }

        if const { !SAT } {
            AU::add(acc, AU::add(p0, p1))
        } else if const { SA || SB } {
            // Same-signed products saturate correctly one at a time. Opposite-signed ones
            // cannot overflow their sum, which is then added once.
            let (acc_s, p0_s, p1_s) = (to_signed::<AU>(acc), to_signed::<AU>(p0), to_signed::<AU>(p1));
            let nested = <AU::Signed>::saturating_add(<AU::Signed>::saturating_add(acc_s, p0_s), p1_s);
            let single = <AU::Signed>::saturating_add(acc_s, <AU::Signed>::add(p0_s, p1_s));
            from_signed::<AU>(<AU::Signed>::blendv_msb(
                <AU::Signed>::bitxor(p0_s, p1_s),
                nested,
                single,
            ))
        } else {
            AU::saturating_add(AU::saturating_add(acc, p0), p1)
        }
    }
}

/// Field `j` of each lane, zero- or sign-extended to the full lane.
#[inline(always)]
fn field<AU, const W: u32, const S: bool>(x: Storage<AU>, j: u32, mask: Storage<AU>) -> Storage<AU>
where
    AU: UnsignedIntegerRegister<Element: From<u32>>,
{
    let top = 8 * core::mem::size_of::<AU::Element>() as u32 - W;
    let f = if j == 0 { x } else { AU::shr(x, j * W) };
    let f = if j * W == top { f } else { AU::bitand(f, mask) };
    if S {
        let h = AU::splat((1u32 << (W - 1)).into());
        AU::sub(AU::bitxor(f, h), h)
    } else {
        f
    }
}

/// Low-half product at accumulator width, signed if either operand is.
#[inline(always)]
fn mul_fields<AU, const SA: bool, const SB: bool>(a: Storage<AU>, b: Storage<AU>) -> Storage<AU>
where
    AU: UnsignedIntegerRegister,
    AU::Signed: BitCastRegister<AU>,
{
    if const { SA || SB } {
        from_signed::<AU>(<AU::Signed>::mul_low_halves(to_signed::<AU>(a), to_signed::<AU>(b)))
    } else {
        AU::mul_low_halves(a, b)
    }
}

#[inline(always)]
fn to_signed<AU>(x: Storage<AU>) -> Storage<AU::Signed>
where
    AU: UnsignedIntegerRegister,
    AU::Signed: BitCastRegister<AU>,
{
    <AU::Signed as BitCastRegister<AU>>::from_bits(x)
}

#[inline(always)]
fn from_signed<AU>(x: Storage<AU::Signed>) -> Storage<AU>
where
    AU: UnsignedIntegerRegister,
{
    <AU as BitCastRegister<AU::Signed>>::from_bits(x)
}
