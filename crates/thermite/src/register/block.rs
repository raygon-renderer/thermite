//! The 16-byte block structure of registers.
//!
//! x86 in-lane shuffles (`shufps`, `unpck*`, `pshufb`, `palignr`) act on each
//! 128-bit block of a wider register independently, while crossing blocks
//! costs a slower permute. Describing every register as a run of 16-byte
//! blocks lets kernels say which kind of movement they need. The block is
//! 16 bytes on every backend, so per-block operations give the same result
//! everywhere.

use core::{marker::PhantomData, mem::MaybeUninit};

use generic_array::{
    ArrayLength, GenericArray,
    typenum::{U1, Unsigned},
};

use super::{CoreRegister, MaskRegister, Register, Storage, SwizzleIndices, lane_bitmask};

/// The mask register of a register's block.
pub type BlockMask<R> = <<R as BlockRegister>::Block as CoreRegister>::Mask;

/// Lane count of a register's block, as a typenum.
pub type BlockLanes<R> = <<R as BlockRegister>::Block as CoreRegister>::Lanes;

/// A one-block index table `I` repeated into every block of an `N`-lane
/// register, as full-width [`SwizzleIndices`].
///
/// With `TWO = false` the indices select within one block (`0..B`). With
/// `TWO = true` they select from the matching blocks of two registers, `0..B`
/// from the first and `B..2B` from the second. Out-of-range indices are a
/// compile error.
pub struct BlockIndices<N, B, I, const TWO: bool>(PhantomData<(N, B, I)>);

impl<N: ArrayLength, B: ArrayLength, I: SwizzleIndices<B>, const TWO: bool> SwizzleIndices<N>
    for BlockIndices<N, B, I, TWO>
{
    const INDICES: GenericArray<u32, N> = const {
        let n = N::USIZE;
        let b = B::USIZE;
        assert!(n % b == 0, "block length must divide the register length");

        let mut out: GenericArray<u32, N> = unsafe { core::mem::zeroed() };
        let src = I::INDICES;

        let dst = out.as_mut_slice();
        let idxs = src.as_slice();

        let mut k = 0;
        while k < n / b {
            let mut j = 0;
            while j < b {
                let idx = idxs[j] as usize;
                let lane = if TWO {
                    assert!(idx < 2 * b, "two-block index out of range");
                    if idx < b { k * b + idx } else { n + k * b + (idx - b) }
                } else {
                    assert!(idx < b, "block index out of range");
                    k * b + idx
                };
                dst[k * b + j] = lane as u32;
                j += 1;
            }
            k += 1;
        }

        core::mem::forget(src);

        out
    };
}

/// Two-block table interleaving the lower (`UPPER = false`) or upper halves
/// of two `B`-lane blocks: `[a0, b0, a1, b1, ..]`.
pub struct InterleaveBlockIndices<B, const UPPER: bool>(PhantomData<B>);

impl<B: ArrayLength, const UPPER: bool> SwizzleIndices<B> for InterleaveBlockIndices<B, UPPER> {
    const INDICES: GenericArray<u32, B> = const {
        let b = B::USIZE;
        let base = if UPPER { b / 2 } else { 0 };

        let mut out: GenericArray<u32, B> = unsafe { core::mem::zeroed() };
        let dst = out.as_mut_slice();

        let mut j = 0;
        while j < b {
            let src = base + j / 2;
            dst[j] = (if j % 2 == 0 { src } else { b + src }) as u32;
            j += 1;
        }

        out
    };
}

/// A register viewed as [`BLOCKS`](Self::BLOCKS) consecutive 16-byte blocks of
/// type [`Block`](Self::Block).
///
/// A register smaller than 16 bytes (the scalar backend's 1-lane registers) is
/// a single partial block, with `Block = Self`.
///
/// Every block index `K` is taken modulo `BLOCKS`. The vector layer
/// bounds-checks it. The wrap lets [`ArrayRegister`](super::array::ArrayRegister)
/// forward its array-wide index to the inner register unchanged, since stable
/// Rust cannot compute `K % R::BLOCKS` as a const argument.
///
/// Masks are not block registers themselves: one mask register can serve
/// several element widths (`KMask8` is the mask of both `f32x8` and `f64x8`
/// on AVX-512), so the block shape of a mask comes from the data register,
/// through the `*_block_mask` methods here.
#[thermite_macros::register_trait]
pub trait BlockRegister: Register {
    /// One block: same element type, at most 16 bytes.
    type Block: BlockRegister<Element = Self::Element, Block = Self::Block, Blocks = U1>;

    /// Number of blocks, as a typenum.
    type Blocks: ArrayLength;

    /// Number of blocks.
    const BLOCKS: usize = <Self::Blocks as Unsigned>::USIZE;

    /// Lanes per block.
    const BLOCK_LANES: usize = <<Self::Block as CoreRegister>::Lanes as Unsigned>::USIZE;

    /// Block `K % BLOCKS`.
    fn extract_block<const K: usize>(value: Storage<Self>) -> Storage<Self::Block> {
        let offset = (K % Self::BLOCKS) * Self::BLOCK_LANES;

        // SAFETY: the block lies inside the register's lanes.
        unsafe { <Self::Block as Register>::load_unaligned(Self::as_slice(&value).as_ptr().add(offset)) }
    }

    /// Replace block `K % BLOCKS` with `block`.
    fn insert_block<const K: usize>(mut value: Storage<Self>, block: Storage<Self::Block>) -> Storage<Self> {
        let offset = (K % Self::BLOCKS) * Self::BLOCK_LANES;

        Self::as_mut_slice(&mut value)[offset..offset + Self::BLOCK_LANES]
            .copy_from_slice(<Self::Block as Register>::as_slice(&block));

        value
    }

    /// `block` repeated into every block.
    fn broadcast_block(block: Storage<Self::Block>) -> Storage<Self> {
        let mut value = Self::EMPTY;

        let dst = Self::as_mut_slice(&mut value).as_mut_ptr();

        crate::__unroll_small!(const for i < (Self::BLOCKS) {
            // SAFETY: block `i` lies inside the register's lanes.
            unsafe { <Self::Block as Register>::store_unaligned(dst.add(i * Self::BLOCK_LANES), block) };
        });

        value
    }

    /// All blocks, lowest first.
    fn to_blocks(value: Storage<Self>) -> GenericArray<Storage<Self::Block>, Self::Blocks> {
        let mut out = MaybeUninit::<GenericArray<Storage<Self::Block>, Self::Blocks>>::uninit();

        let src = Self::as_slice(&value).as_ptr();
        let dst = out.as_mut_ptr() as *mut Storage<Self::Block>;

        // Literal indices, so the array splits into registers instead of staging
        // through the stack.
        crate::__unroll_small!(const for i < (Self::BLOCKS) {
            // SAFETY: block `i` lies inside the register's lanes, and `dst` has `BLOCKS` slots.
            unsafe {
                dst.add(i).write(<Self::Block as Register>::load_unaligned(src.add(i * Self::BLOCK_LANES)))
            };
        });

        // SAFETY: every slot was written above.
        unsafe { out.assume_init() }
    }

    /// Inverse of [`to_blocks`](Self::to_blocks).
    fn from_blocks(blocks: GenericArray<Storage<Self::Block>, Self::Blocks>) -> Storage<Self> {
        let mut value = Self::EMPTY;

        let dst = Self::as_mut_slice(&mut value).as_mut_ptr();

        crate::__unroll_small!(const for i < (Self::BLOCKS) {
            // SAFETY: block `i` lies inside the register's lanes.
            unsafe { <Self::Block as Register>::store_unaligned(dst.add(i * Self::BLOCK_LANES), blocks[i]) };
        });

        value
    }

    /// The lanes of `mask` covering block `K % BLOCKS`.
    fn extract_block_mask<const K: usize>(mask: Storage<Self::Mask>) -> Storage<BlockMask<Self>> {
        let offset = (K % Self::BLOCKS) * Self::BLOCK_LANES;

        if let Some(bits) = <Self::Mask as MaskRegister>::native_bitmask(mask) {
            // bits above the block's lane count are ignored
            return <BlockMask<Self> as MaskRegister>::from_native_bitmask(bits >> offset);
        }

        let mut out = <BlockMask<Self> as MaskRegister>::FALSY;

        let mut i = 0;
        while i < Self::BLOCK_LANES {
            if <Self::Mask as MaskRegister>::test(mask, offset + i) {
                out = <BlockMask<Self> as MaskRegister>::set(out, i, true);
            }
            i += 1;
        }

        out
    }

    /// Replace the lanes of `mask` covering block `K % BLOCKS` with `block`.
    fn insert_block_mask<const K: usize>(
        mask: Storage<Self::Mask>,
        block: Storage<BlockMask<Self>>,
    ) -> Storage<Self::Mask> {
        let offset = (K % Self::BLOCKS) * Self::BLOCK_LANES;

        if let (Some(bits), Some(b)) = (
            <Self::Mask as MaskRegister>::native_bitmask(mask),
            <BlockMask<Self> as MaskRegister>::native_bitmask(block),
        ) {
            let window = lane_bitmask(Self::BLOCK_LANES) << offset;

            return <Self::Mask as MaskRegister>::from_native_bitmask((bits & !window) | ((b << offset) & window));
        }

        let mut out = mask;

        let mut i = 0;
        while i < Self::BLOCK_LANES {
            let lane = <BlockMask<Self> as MaskRegister>::test(block, i);
            out = <Self::Mask as MaskRegister>::set(out, offset + i, lane);
            i += 1;
        }

        out
    }

    /// The block mask `block` repeated into every block.
    fn broadcast_block_mask(block: Storage<BlockMask<Self>>) -> Storage<Self::Mask> {
        if const { <Self::Lanes as Unsigned>::USIZE <= 64 } {
            if let Some(b) = <BlockMask<Self> as MaskRegister>::native_bitmask(block) {
                let b = b & lane_bitmask(Self::BLOCK_LANES);

                let mut bits = 0u64;
                let mut i = 0;
                while i < Self::BLOCKS {
                    bits |= b << (i * Self::BLOCK_LANES);
                    i += 1;
                }

                return <Self::Mask as MaskRegister>::from_native_bitmask(bits);
            }
        }

        let mut out = <Self::Mask as MaskRegister>::FALSY;

        let mut i = 0;
        while i < Self::BLOCK_LANES {
            if <BlockMask<Self> as MaskRegister>::test(block, i) {
                let mut k = 0;
                while k < Self::BLOCKS {
                    out = <Self::Mask as MaskRegister>::set(out, k * Self::BLOCK_LANES + i, true);
                    k += 1;
                }
            }
            i += 1;
        }

        out
    }

    /// Permute the lanes of every block by the same one-block table `I`
    /// (indices `0..BLOCK_LANES`).
    fn permute_in_blocks_const<I: SwizzleIndices<BlockLanes<Self>>>(value: Storage<Self>) -> Storage<Self> {
        Self::permutev_const::<BlockIndices<Self::Lanes, BlockLanes<Self>, I, false>>(value)
    }

    /// Shuffle every block pair of `a` and `b` by the same two-block table `I`
    /// (indices `0..BLOCK_LANES` from `a`'s block, `BLOCK_LANES..2*BLOCK_LANES`
    /// from `b`'s).
    fn shuffle_in_blocks_const<I: SwizzleIndices<BlockLanes<Self>>>(
        a: Storage<Self>,
        b: Storage<Self>,
    ) -> Storage<Self> {
        Self::swizzle_const::<BlockIndices<Self::Lanes, BlockLanes<Self>, I, true>>(a, b)
    }

    /// Interleave the lower halves of each block pair: `[a0, b0, a1, b1, ..]`
    /// per block (x86 `unpcklps` and friends).
    fn interleave_lower_in_blocks(a: Storage<Self>, b: Storage<Self>) -> Storage<Self> {
        Self::shuffle_in_blocks_const::<InterleaveBlockIndices<BlockLanes<Self>, false>>(a, b)
    }

    /// Interleave the upper halves of each block pair (x86 `unpckhps` and
    /// friends).
    fn interleave_upper_in_blocks(a: Storage<Self>, b: Storage<Self>) -> Storage<Self> {
        Self::shuffle_in_blocks_const::<InterleaveBlockIndices<BlockLanes<Self>, true>>(a, b)
    }

    /// Block `k` from `b` where bit `k` of `PICK` is set, else from `a`.
    fn select_blocks<const PICK: u32>(a: Storage<Self>, b: Storage<Self>) -> Storage<Self> {
        let mut out = Self::to_blocks(a);
        let from_b = Self::to_blocks(b);

        crate::__unroll_small!(const for i < (Self::BLOCKS) {
            if (PICK >> i) & 1 != 0 {
                out[i] = from_b[i];
            }
        });

        Self::from_blocks(out)
    }
}

/// A [`BlockRegister`] made of whole 16-byte blocks, with no partial block.
///
/// [`ArrayRegister`](super::array::ArrayRegister) over such a register takes
/// its blocks from the inner register, and arrays of bare scalars are stamped
/// separately.
pub trait FullBlockRegister: BlockRegister {}
