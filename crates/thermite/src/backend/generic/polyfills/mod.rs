use crate::register::*;

pub mod bits;
pub mod casts;
pub mod compress;
pub mod conflict;
pub mod divider;
pub mod dot;
pub mod expand;
pub mod interleave;
pub mod math;
pub mod rem;
pub mod scan;
pub mod sort;

pub use bits::*;
pub use casts::*;
pub use compress::*;
pub use conflict::*;
pub use divider::*;
pub use expand::*;
pub use interleave::*;
pub use math::*;
pub use rem::{rem_quot, rem_quot_widened, rem_quot_with};
pub use scan::*;
pub use sort::*;

use generic_array::{ArrayLength, GenericArray, sequence::GenericSequence};

#[inline(always)]
pub fn zeroupper_mask<Z: ZeroUpper, N: ArrayLength>() -> GenericArray<bool, N> {
    GenericArray::generate(|i| i < Z::N)
}

/// `values[offset..]` in the low lanes, zeros in every lane past the end of `values`:
/// the padded register a small-table `lookup` permutes. One masked load, no stack
/// copy (a `zeroed()` + `copy_from_slice` pad compiles to a `memcpy` call, since the
/// length is not constant). Masked loads are cheap on Zen 2-4, and masked STORES
/// are the microcoded ones.
///
/// Any `offset` is accepted: past the end, every lane is zero and nothing is read.
#[inline(always)]
pub fn load_table_prefix<R: Register>(values: &[R::Element], offset: usize) -> Storage<R> {
    let n = values.len().saturating_sub(offset);
    let bits = if n >= 64 { u64::MAX } else { (1u64 << n) - 1 };
    // SAFETY: only lanes below `n` are read, and those lie inside `values`.
    // `wrapping_add` because with `n == 0` the pointer may point past the end.
    unsafe {
        R::load_z(
            <R::Mask as MaskRegister>::from_native_bitmask(bits),
            values.as_ptr().wrapping_add(offset),
        )
    }
}

/// The lane loop behind [`Register::lookup`]'s default, for overrides that only cover
/// some table lengths.
///
/// # Safety
/// Every index must be in bounds for `values`. Checked in debug builds only.
#[inline(always)]
pub unsafe fn lookup_scalar<R: Register>(values: &[R::Element], indices: Storage<R::Unsigned>) -> Storage<R> {
    let indices = <R::Unsigned as Register>::as_slice(&indices);

    let mut res = R::EMPTY;
    let resa = R::as_mut_slice(&mut res);

    for i in 0..R::lanes() {
        // SAFETY: an in-bounds index fits `usize` and addresses an element.
        let idx: usize = unsafe { indices[i].try_into().unwrap_unchecked() };
        debug_assert!(idx < values.len(), "lookup index out of bounds");

        resa[i] = unsafe { *values.get_unchecked(idx) };
    }

    res
}

/// Integer remainder from the quotient, `a - (a / b) * b`, in wrapping SIMD
/// multiply and subtract. No ISA here divides integers in vectors, so this saves a
/// second per-lane division loop. It is exact for truncating division, including
/// `MIN % -1 == 0`, and gives `x % 0 == x` because `div` returns 0 for a zero
/// divisor, keeping `a == (a / b) * b + a % b` for every `b`.
#[inline(always)]
pub fn int_rem_via_div<R: IntegerRegister>(lhs: Storage<R>, rhs: Storage<R>) -> Storage<R> {
    R::sub(lhs, R::mul(R::div(lhs, rhs), rhs))
}
