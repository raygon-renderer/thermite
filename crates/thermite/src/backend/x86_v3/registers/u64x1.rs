//! 1-lane `u64` register tagged `X86V3`. Storage is the bare `u64`. The bodies are the
//! plain integer ops, and the tag lets LLVM pick `popcnt` (and `lzcnt`/`tzcnt` under
//! `x86v3_full`) from the dispatched trampoline's features.

use generic_array::{GenericArray, typenum};

use crate::register::{
    BitshiftRegister, BitwiseRegister, CoreRegister, IndexableRegister, IntegerRegister, InterleaveRegister,
    MaskElement, NumericRegister, PartialOrdRegister, PermuteRegister, Register, ShuffleRegister, Storage,
    UnsignedIntegerRegister, ZeroUpper,
};

#[cfg_attr(not(feature = "document_registers"), doc(hidden))]
#[derive(Debug, Clone, Copy, Hash)]
pub struct U64x1V3;

#[thermite_macros::inline_always]
impl CoreRegister for U64x1V3 {
    type Lanes = typenum::U1;
    type Storage = u64;
    type Mask = bool;

    const IS_EMULATED: bool = false;
    const EMPTY: Storage<Self> = 0;
    const HAS_EQUAL_SIZE_MASK: bool = false;

    fn blendv(mask: Storage<Self::Mask>, lhs: Storage<Self>, rhs: Storage<Self>) -> Storage<Self> {
        core::hint::select_unpredictable(mask, rhs, lhs)
    }

    fn zz(mask: Storage<Self::Mask>, value: Storage<Self>) -> Storage<Self> {
        core::hint::select_unpredictable(mask, value, 0)
    }

    fn nz(mask: Storage<Self::Mask>, value: Storage<Self>) -> Storage<Self> {
        core::hint::select_unpredictable(mask, 0, value)
    }

    fn zeroupper_z<Z: ZeroUpper>(value: Storage<Self>) -> Storage<Self> {
        if const { Z::N >= 1 } { value } else { Self::EMPTY }
    }

    fn from_mask(mask: Storage<Self::Mask>) -> Storage<Self> {
        u64::from_bool(mask)
    }
}

#[thermite_macros::inline_always]
impl BitwiseRegister for U64x1V3 {
    fn bitxor(lhs: Storage<Self>, rhs: Storage<Self>) -> Storage<Self> {
        lhs ^ rhs
    }

    fn bitand(lhs: Storage<Self>, rhs: Storage<Self>) -> Storage<Self> {
        lhs & rhs
    }

    fn bitor(lhs: Storage<Self>, rhs: Storage<Self>) -> Storage<Self> {
        lhs | rhs
    }

    fn not(value: Storage<Self>) -> Storage<Self> {
        !value
    }
}

#[thermite_macros::inline_always]
impl InterleaveRegister for U64x1V3 {
    fn interleave(a: Storage<Self>, b: Storage<Self>) -> (Storage<Self>, Storage<Self>) {
        (a, b)
    }

    fn deinterleave(a: Storage<Self>, b: Storage<Self>) -> (Storage<Self>, Storage<Self>) {
        (a, b)
    }
}

#[thermite_macros::inline_always]
impl Register for U64x1V3 {
    type Element = u64;

    type Signed = super::I64x1V3;
    type Unsigned = Self;

    fn into_mask(value: Storage<Self>) -> Storage<Self::Mask> {
        value.to_bool()
    }

    fn blendv_msb(sel: Storage<Self>, on_clear: Storage<Self>, on_set: Storage<Self>) -> Storage<Self> {
        if (sel >> (u64::BITS - 1)) != 0 { on_set } else { on_clear }
    }

    fn new(value: GenericArray<Self::Element, Self::Lanes>) -> Storage<Self> {
        value[0]
    }

    fn single(value: Self::Element) -> Storage<Self> {
        value
    }

    fn splat(value: Self::Element) -> Storage<Self> {
        value
    }

    fn broadcast<const I: usize>(value: Storage<Self>) -> Storage<Self> {
        value
    }

    fn reverse(value: Storage<Self>) -> Storage<Self> {
        value
    }

    fn swap_bytes(value: Storage<Self>) -> Storage<Self> {
        value.swap_bytes()
    }

    const HAS_PERMUTEV: bool = false;

    fn permutev(value: Storage<Self>, _idxs: Storage<Self::Unsigned>) -> Storage<Self> {
        value
    }

    fn swizzle(a: Storage<Self>, b: Storage<Self>, idxs: Storage<Self::Unsigned>) -> Storage<Self> {
        if idxs & 0b1 == 0 { a } else { b }
    }
}

impl<I> IndexableRegister<I> for U64x1V3 where I: IntegerRegister<Lanes = Self::Lanes> {}

#[thermite_macros::inline_always]
impl BitshiftRegister for U64x1V3 {
    const HAS_TRUE_SHIFTV: bool = true;
    const HAS_WIDE_BYTE_SHIFTS: bool = true;

    fn bshli<const IMM8: i32>(value: Storage<Self>) -> Storage<Self> {
        value.unbounded_shl((8 * IMM8) as u32)
    }

    fn bshri<const IMM8: i32>(value: Storage<Self>) -> Storage<Self> {
        value.unbounded_shr((8 * IMM8) as u32)
    }

    fn shl(value: Storage<Self>, shift: u32) -> Storage<Self> {
        value.unbounded_shl(shift)
    }

    fn shr(value: Storage<Self>, shift: u32) -> Storage<Self> {
        value.unbounded_shr(shift)
    }

    fn shlv(value: Storage<Self>, shifts: Storage<Self::Unsigned>) -> Storage<Self> {
        value.unbounded_shl(shifts as u32)
    }

    fn shrv(value: Storage<Self>, shifts: Storage<Self::Unsigned>) -> Storage<Self> {
        value.unbounded_shr(shifts as u32)
    }

    fn shli<const IMM8: i32>(value: Storage<Self>) -> Storage<Self> {
        value.unbounded_shl(IMM8 as u32)
    }

    fn shri<const IMM8: i32>(value: Storage<Self>) -> Storage<Self> {
        value.unbounded_shr(IMM8 as u32)
    }

    fn rolv(value: Storage<Self>, shifts: Storage<Self::Unsigned>) -> Storage<Self> {
        Self::rol(value, shifts as u32)
    }

    fn rorv(value: Storage<Self>, shifts: Storage<Self::Unsigned>) -> Storage<Self> {
        Self::ror(value, shifts as u32)
    }

    fn rol(value: Storage<Self>, shift: u32) -> Storage<Self> {
        value.rotate_left(shift)
    }

    fn ror(value: Storage<Self>, shift: u32) -> Storage<Self> {
        value.rotate_right(shift)
    }

    fn reverse_bits(value: Storage<Self>) -> Storage<Self> {
        value.reverse_bits()
    }
}

#[thermite_macros::inline_always]
impl ShuffleRegister for U64x1V3 {
    fn shuffle<const IMM8: i32>(lhs: Storage<Self>, rhs: Storage<Self>) -> Storage<Self> {
        if IMM8 & 0b01 == 0 { lhs } else { rhs }
    }
}

#[thermite_macros::inline_always]
impl PermuteRegister for U64x1V3 {
    fn permute<const IMM8: i32>(value: Storage<Self>) -> Storage<Self> {
        value
    }
}

#[thermite_macros::inline_always]
impl PartialOrdRegister for U64x1V3 {
    fn gt(lhs: Storage<Self>, rhs: Storage<Self>) -> Storage<Self::Mask> {
        lhs > rhs
    }

    fn eq(lhs: Storage<Self>, rhs: Storage<Self>) -> Storage<Self::Mask> {
        lhs == rhs
    }

    fn ge(lhs: Storage<Self>, rhs: Storage<Self>) -> Storage<Self::Mask> {
        lhs >= rhs
    }

    fn lt(lhs: Storage<Self>, rhs: Storage<Self>) -> Storage<Self::Mask> {
        lhs < rhs
    }

    fn le(lhs: Storage<Self>, rhs: Storage<Self>) -> Storage<Self::Mask> {
        lhs <= rhs
    }

    fn ne(lhs: Storage<Self>, rhs: Storage<Self>) -> Storage<Self::Mask> {
        lhs != rhs
    }
}

#[thermite_macros::inline_always]
impl NumericRegister for U64x1V3 {
    const ZERO: Storage<Self> = 0;
    const ONE: Storage<Self> = 1;
    const TWO: Storage<Self> = 2;

    const MIN: Storage<Self> = u64::MIN;
    const MAX: Storage<Self> = u64::MAX;

    fn min_element(value: Storage<Self>) -> Self::Element {
        value
    }

    fn max_element(value: Storage<Self>) -> Self::Element {
        value
    }

    fn sum_elements(value: Storage<Self>) -> Self::Element {
        value
    }

    fn prod_elements(value: Storage<Self>) -> Self::Element {
        value
    }

    fn pairwise_sum(lo: Storage<Self>, hi: Storage<Self>) -> Storage<Self> {
        lo.wrapping_add(hi)
    }

    fn offset() -> Storage<Self> {
        1
    }

    fn indexed() -> Storage<Self> {
        0
    }

    fn add(lhs: Storage<Self>, rhs: Storage<Self>) -> Storage<Self> {
        lhs.wrapping_add(rhs)
    }

    fn sub(lhs: Storage<Self>, rhs: Storage<Self>) -> Storage<Self> {
        lhs.wrapping_sub(rhs)
    }

    fn mul(lhs: Storage<Self>, rhs: Storage<Self>) -> Storage<Self> {
        lhs.wrapping_mul(rhs)
    }

    // `x / 0 == 0` and `x % 0 == x`, like the SIMD backends.
    fn div(lhs: Storage<Self>, rhs: Storage<Self>) -> Storage<Self> {
        if rhs == 0 { 0 } else { lhs.wrapping_div(rhs) }
    }

    fn rem(lhs: Storage<Self>, rhs: Storage<Self>) -> Storage<Self> {
        if rhs == 0 { lhs } else { lhs.wrapping_rem(rhs) }
    }

    fn min(lhs: Storage<Self>, rhs: Storage<Self>) -> Storage<Self> {
        lhs.min(rhs)
    }

    fn max(lhs: Storage<Self>, rhs: Storage<Self>) -> Storage<Self> {
        lhs.max(rhs)
    }

    fn sort(value: Storage<Self>) -> Storage<Self> {
        value
    }
}

#[thermite_macros::inline_always]
impl IntegerRegister for U64x1V3 {
    fn mulhi(lhs: Storage<Self>, rhs: Storage<Self>) -> Storage<Self> {
        (((lhs as u128) * (rhs as u128)) >> u64::BITS) as u64
    }

    fn mullo(lhs: Storage<Self>, rhs: Storage<Self>) -> Storage<Self> {
        lhs.wrapping_mul(rhs)
    }

    fn saturating_add(lhs: Storage<Self>, rhs: Storage<Self>) -> Storage<Self> {
        lhs.saturating_add(rhs)
    }

    fn saturating_sub(lhs: Storage<Self>, rhs: Storage<Self>) -> Storage<Self> {
        lhs.saturating_sub(rhs)
    }

    fn wrapping_sum(value: Storage<Self>) -> Self::Element {
        value
    }

    fn wrapping_product(value: Storage<Self>) -> Self::Element {
        value
    }

    fn div_branched(value: Storage<Self>, divider: crate::divider::Divider<Self::Element>) -> Storage<Self> {
        divider.divide(value)
    }

    fn div_branchfree(value: Storage<Self>, divider: crate::divider::BranchfreeDivider<Self::Element>) -> Storage<Self> {
        divider.divide(value)
    }

    fn divv_branchfree(value: Storage<Self>, dividers: crate::divider::vector::VectorDivider<Self>) -> Storage<Self> {
        let m = dividers.multipliers;
        let s = dividers.shifts;

        crate::divider::BranchfreeDivider::<u64>::new(m.0, s.0 as i8 as u8).divide(value)
    }

    const HAS_HARDWARE_POPCNT: bool = true;

    fn count_ones(value: Storage<Self>) -> Storage<Self> {
        value.count_ones() as u64
    }

    fn count_zeros(value: Storage<Self>) -> Storage<Self> {
        value.count_zeros() as u64
    }

    fn leading_zeros(value: Storage<Self>) -> Storage<Self> {
        value.leading_zeros() as u64
    }

    fn trailing_zeros(value: Storage<Self>) -> Storage<Self> {
        value.trailing_zeros() as u64
    }

    fn leading_ones(value: Storage<Self>) -> Storage<Self> {
        value.leading_ones() as u64
    }

    fn trailing_ones(value: Storage<Self>) -> Storage<Self> {
        value.trailing_ones() as u64
    }
}

#[thermite_macros::inline_always]
impl UnsignedIntegerRegister for U64x1V3 {
    fn ilog2p1(value: Storage<Self>) -> Storage<Self> {
        (u64::BITS - value.leading_zeros()) as u64
    }

    // Every bit at or below the highest set bit, as the SIMD smear computes it.
    fn next_power_of_two_m1(value: Storage<Self>) -> Storage<Self> {
        u64::MAX.checked_shr(value.leading_zeros()).unwrap_or(0)
    }

    fn is_power_of_two(value: Storage<Self>) -> Storage<Self::Mask> {
        value.is_power_of_two()
    }

    fn parity(value: Storage<Self>) -> Storage<Self> {
        value.count_ones() as u64 & 1
    }

    fn carrying_add(lhs: Storage<Self>, rhs: Storage<Self>, carry: Storage<Self>) -> (Storage<Self>, Storage<Self>) {
        let (s, c1) = lhs.overflowing_add(rhs);
        let (s, c2) = s.overflowing_add(carry);
        (s, (c1 | c2) as u64)
    }

    fn borrowing_sub(lhs: Storage<Self>, rhs: Storage<Self>, borrow: Storage<Self>) -> (Storage<Self>, Storage<Self>) {
        let (d, b1) = lhs.overflowing_sub(rhs);
        let (d, b2) = d.overflowing_sub(borrow);
        (d, (b1 | b2) as u64)
    }
}
