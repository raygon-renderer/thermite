//! 1-lane `f32` register tagged `X86V4Default`. Storage is the bare `f32`. The tag is what
//! lets a dispatched body keep AVX-512 codegen (`vfmadd*ss`, `vroundss`, `vrcpss`) on a
//! single lane.

use core::cfg_select;

use generic_array::{GenericArray, typenum};

use crate::register::{
    BitwiseRegister, CoreRegister, FloatElement, FloatRegister, IndexableRegister, IntegerRegister, InterleaveRegister, MaskElement,
    NativeCapability, NumericRegister, PartialOrdRegister, PermuteRegister, Register, ShuffleRegister, SignedRegister,
    Storage, ZeroUpper,
};

use super::arch;

#[cfg_attr(not(feature = "document_registers"), doc(hidden))]
#[derive(Debug, Clone, Copy, Hash)]
pub struct F32x1V4;

#[thermite_macros::inline_always]
impl CoreRegister for F32x1V4 {
    type Lanes = typenum::U1;
    type Storage = f32;
    type Mask = bool;

    const IS_EMULATED: bool = false;
    const EMPTY: Storage<Self> = 0.0;
    const HAS_EQUAL_SIZE_MASK: bool = false;

    fn blendv(mask: Storage<Self::Mask>, lhs: Storage<Self>, rhs: Storage<Self>) -> Storage<Self> {
        core::hint::select_unpredictable(mask, rhs, lhs)
    }

    fn zz(mask: Storage<Self::Mask>, value: Storage<Self>) -> Storage<Self> {
        core::hint::select_unpredictable(mask, value, 0.0)
    }

    fn nz(mask: Storage<Self::Mask>, value: Storage<Self>) -> Storage<Self> {
        core::hint::select_unpredictable(mask, 0.0, value)
    }

    fn zeroupper_z<Z: ZeroUpper>(value: Storage<Self>) -> Storage<Self> {
        if const { Z::N >= 1 } { value } else { Self::EMPTY }
    }

    fn from_mask(mask: Storage<Self::Mask>) -> Storage<Self> {
        f32::from_bool(mask)
    }
}

#[thermite_macros::inline_always]
impl BitwiseRegister for F32x1V4 {
    fn bitxor(lhs: Storage<Self>, rhs: Storage<Self>) -> Storage<Self> {
        f32::from_bits(lhs.to_bits() ^ rhs.to_bits())
    }

    fn bitand(lhs: Storage<Self>, rhs: Storage<Self>) -> Storage<Self> {
        f32::from_bits(lhs.to_bits() & rhs.to_bits())
    }

    fn bitor(lhs: Storage<Self>, rhs: Storage<Self>) -> Storage<Self> {
        f32::from_bits(lhs.to_bits() | rhs.to_bits())
    }

    fn not(value: Storage<Self>) -> Storage<Self> {
        f32::from_bits(!value.to_bits())
    }
}

#[thermite_macros::inline_always]
impl InterleaveRegister for F32x1V4 {
    fn interleave(a: Storage<Self>, b: Storage<Self>) -> (Storage<Self>, Storage<Self>) {
        (a, b)
    }

    fn deinterleave(a: Storage<Self>, b: Storage<Self>) -> (Storage<Self>, Storage<Self>) {
        (a, b)
    }
}

#[thermite_macros::inline_always]
impl Register for F32x1V4 {
    type Element = f32;

    type Signed = super::I32x1V4;
    type Unsigned = super::U32x1V4;

    fn into_mask(value: Storage<Self>) -> Storage<Self::Mask> {
        value.to_bool()
    }

    fn blendv_msb(sel: Storage<Self>, on_clear: Storage<Self>, on_set: Storage<Self>) -> Storage<Self> {
        if sel.is_sign_negative() { on_set } else { on_clear }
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
        f32::from_bits(value.to_bits().swap_bytes())
    }

    const HAS_PERMUTEV: bool = false;

    fn permutev(value: Storage<Self>, _idxs: Storage<Self::Unsigned>) -> Storage<Self> {
        value
    }

    fn swizzle(a: Storage<Self>, b: Storage<Self>, idxs: Storage<Self::Unsigned>) -> Storage<Self> {
        if idxs & 0b1 == 0 { a } else { b }
    }
}

impl<I> IndexableRegister<I> for F32x1V4 where I: IntegerRegister<Lanes = Self::Lanes> {}

#[thermite_macros::inline_always]
impl ShuffleRegister for F32x1V4 {
    fn shuffle<const IMM8: i32>(lhs: Storage<Self>, rhs: Storage<Self>) -> Storage<Self> {
        if IMM8 & 0b01 == 0 { lhs } else { rhs }
    }
}

#[thermite_macros::inline_always]
impl PermuteRegister for F32x1V4 {
    fn permute<const IMM8: i32>(value: Storage<Self>) -> Storage<Self> {
        value
    }
}

#[thermite_macros::inline_always]
impl PartialOrdRegister for F32x1V4 {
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
impl NumericRegister for F32x1V4 {
    const ZERO: Storage<Self> = 0.0;
    const ONE: Storage<Self> = 1.0;
    const TWO: Storage<Self> = 2.0;

    const MIN: Storage<Self> = f32::MIN;
    const MAX: Storage<Self> = f32::MAX;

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
        lo + hi
    }

    fn offset() -> Storage<Self> {
        1.0
    }

    fn indexed() -> Storage<Self> {
        0.0
    }

    // Strict IEEE-754, like the wide registers (`vaddss` is not reassociable either).
    fn add(lhs: Storage<Self>, rhs: Storage<Self>) -> Storage<Self> {
        lhs + rhs
    }

    fn sub(lhs: Storage<Self>, rhs: Storage<Self>) -> Storage<Self> {
        lhs - rhs
    }

    fn mul(lhs: Storage<Self>, rhs: Storage<Self>) -> Storage<Self> {
        lhs * rhs
    }

    fn div(lhs: Storage<Self>, rhs: Storage<Self>) -> Storage<Self> {
        lhs / rhs
    }

    fn rem(lhs: Storage<Self>, rhs: Storage<Self>) -> Storage<Self> {
        lhs % rhs
    }

    fn sort(value: Storage<Self>) -> Storage<Self> {
        value
    }

    // Same tie/NaN semantics as the scalar oracle: min/max(x, NaN) = x, and signed
    // zeros ordered regardless of operand order.
    #[cfg(feature = "strict_ieee754")]
    fn min(lhs: Storage<Self>, rhs: Storage<Self>) -> Storage<Self> {
        if rhs != rhs {
            lhs
        } else if lhs == rhs {
            f32::from_bits(lhs.to_bits() | rhs.to_bits())
        } else if lhs < rhs {
            lhs
        } else {
            rhs
        }
    }

    #[cfg(feature = "strict_ieee754")]
    fn max(lhs: Storage<Self>, rhs: Storage<Self>) -> Storage<Self> {
        if rhs != rhs {
            lhs
        } else if lhs == rhs {
            f32::from_bits(lhs.to_bits() & rhs.to_bits())
        } else if lhs < rhs {
            rhs
        } else {
            lhs
        }
    }

    #[cfg(not(feature = "strict_ieee754"))]
    fn min(lhs: Storage<Self>, rhs: Storage<Self>) -> Storage<Self> {
        core::hint::select_unpredictable(lhs < rhs, lhs, rhs)
    }

    #[cfg(not(feature = "strict_ieee754"))]
    fn max(lhs: Storage<Self>, rhs: Storage<Self>) -> Storage<Self> {
        core::hint::select_unpredictable(lhs < rhs, rhs, lhs)
    }
}

#[thermite_macros::inline_always]
impl SignedRegister for F32x1V4 {
    const NEG_ONE: Storage<Self> = -1.0;
    const MIN_POSITIVE: Storage<Self> = f32::MIN_POSITIVE;

    fn neg(value: Storage<Self>) -> Storage<Self> {
        -value
    }

    fn abs(value: Storage<Self>) -> Storage<Self> {
        value.abs()
    }

    fn signum(value: Storage<Self>) -> Storage<Self> {
        value.signum()
    }

    fn copysign(lhs: Storage<Self>, rhs: Storage<Self>) -> Storage<Self> {
        lhs.copysign(rhs)
    }

    fn is_negative(value: Storage<Self>) -> Storage<Self::Mask> {
        value.is_sign_negative()
    }

    fn is_positive(value: Storage<Self>) -> Storage<Self::Mask> {
        value.is_sign_positive()
    }

    fn neg_c(mask: Storage<Self::Mask>, value: Storage<Self>) -> Storage<Self> {
        if mask { -value } else { value }
    }
}

#[thermite_macros::inline_always]
impl FloatRegister for F32x1V4 {
    type Bits = super::U32x1V4;
    type SignedBits = super::I32x1V4;
    type ExtendedPrecision = super::F64x1V4;

    const HAS_NATIVE_FMA: tribool::Tribool = tribool::True;

    const HALF: Storage<Self> = 0.5;
    const NEG_ZERO: Storage<Self> = -0.0;
    const INFINITY: Storage<Self> = f32::INFINITY;
    const NEG_INFINITY: Storage<Self> = f32::NEG_INFINITY;
    const NAN: Storage<Self> = f32::NAN;
    const EPSILON: Storage<Self> = f32::EPSILON;

    const EXP_MASK: Storage<Self::Bits> = f32::INFINITY.to_bits();

    const HAS_APPROX_RSQRT: bool = cfg!(not(feature = "strict_ieee754"));
    const HAS_APPROX_RCP: bool = cfg!(not(feature = "strict_ieee754"));

    fn mul_add(lhs: Storage<Self>, rhs: Storage<Self>, acc: Storage<Self>) -> Storage<Self> {
        unsafe { arch::_mm_cvtss_f32(arch::_mm_fmadd_ss(arch::_mm_set_ss(lhs), arch::_mm_set_ss(rhs), arch::_mm_set_ss(acc))) }
    }

    fn mul_sub(lhs: Storage<Self>, rhs: Storage<Self>, acc: Storage<Self>) -> Storage<Self> {
        unsafe { arch::_mm_cvtss_f32(arch::_mm_fmsub_ss(arch::_mm_set_ss(lhs), arch::_mm_set_ss(rhs), arch::_mm_set_ss(acc))) }
    }

    fn nmul_add(lhs: Storage<Self>, rhs: Storage<Self>, acc: Storage<Self>) -> Storage<Self> {
        unsafe { arch::_mm_cvtss_f32(arch::_mm_fnmadd_ss(arch::_mm_set_ss(lhs), arch::_mm_set_ss(rhs), arch::_mm_set_ss(acc))) }
    }

    fn nmul_sub(lhs: Storage<Self>, rhs: Storage<Self>, acc: Storage<Self>) -> Storage<Self> {
        unsafe { arch::_mm_cvtss_f32(arch::_mm_fnmsub_ss(arch::_mm_set_ss(lhs), arch::_mm_set_ss(rhs), arch::_mm_set_ss(acc))) }
    }

    fn sqrt(value: Storage<Self>) -> Storage<Self> {
        unsafe { arch::_mm_cvtss_f32(arch::_mm_sqrt_ss(arch::_mm_set_ss(value))) }
    }

    fn rsqrt(value: Storage<Self>) -> Storage<Self> {
        cfg_select! {
            feature = "strict_ieee754" => Self::rcp(Self::sqrt(value)),
            _ => unsafe { arch::_mm_cvtss_f32(arch::_mm_rsqrt_ss(arch::_mm_set_ss(value))) },
        }
    }

    // `vrcpss`, not `vrcp14ss`: LLVM sees through the legacy intrinsic's upper lanes, but the
    // AVX-512 scalar forms keep a blend to zero them.
    fn rcp(value: Storage<Self>) -> Storage<Self> {
        cfg_select! {
            feature = "strict_ieee754" => 1.0 / value,
            _ => unsafe { arch::_mm_cvtss_f32(arch::_mm_rcp_ss(arch::_mm_set_ss(value))) },
        }
    }

    // `_mm_round_ss` rather than `_mm_roundscale_ss` for the same reason; both select `vroundss`.
    fn floor(value: Storage<Self>) -> Storage<Self> {
        unsafe {
            let v = arch::_mm_set_ss(value);
            arch::_mm_cvtss_f32(arch::_mm_round_ss(v, v, arch::_MM_FROUND_TO_NEG_INF | arch::_MM_FROUND_NO_EXC))
        }
    }

    fn ceil(value: Storage<Self>) -> Storage<Self> {
        unsafe {
            let v = arch::_mm_set_ss(value);
            arch::_mm_cvtss_f32(arch::_mm_round_ss(v, v, arch::_MM_FROUND_TO_POS_INF | arch::_MM_FROUND_NO_EXC))
        }
    }

    // Ties to even, matching the wide registers.
    fn round(value: Storage<Self>) -> Storage<Self> {
        unsafe {
            let v = arch::_mm_set_ss(value);
            arch::_mm_cvtss_f32(arch::_mm_round_ss(v, v, arch::_MM_FROUND_TO_NEAREST_INT | arch::_MM_FROUND_NO_EXC))
        }
    }

    fn trunc(value: Storage<Self>) -> Storage<Self> {
        unsafe {
            let v = arch::_mm_set_ss(value);
            arch::_mm_cvtss_f32(arch::_mm_round_ss(v, v, arch::_MM_FROUND_TO_ZERO | arch::_MM_FROUND_NO_EXC))
        }
    }

    fn next_up(value: Storage<Self>) -> Storage<Self> {
        FloatElement::next_up(value)
    }

    fn next_down(value: Storage<Self>) -> Storage<Self> {
        FloatElement::next_down(value)
    }

    const NATIVE_CAP: NativeCapability = NativeCapability::NONE;

    unsafe fn block_autovectorization(value: &mut Storage<Self>) {
        // Pure compiler barrier that keeps the value in an xmm register.
        #[cfg(target_arch = "x86_64")]
        unsafe {
            core::arch::asm!("/* {0} */", inout(xmm_reg) *value, options(nomem, nostack, preserves_flags));
        }
    }
}
