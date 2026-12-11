//! Vectors viewed as runs of 16-byte blocks.
//!
//! x86 in-lane shuffles act on each 128-bit block of a wider register
//! independently, while moving data across blocks costs a slower permute.
//! [`BlockVector`] names that structure: [`Block`](BlockVector::Block) is the
//! 16-byte sibling of a vector (`f32x4` for any `f32` vector of 4 or more
//! lanes), and the block ops move whole blocks between the two. The block is
//! 16 bytes on every backend, so results never depend on the host.
//!
//! The typed subtraits ([`FloatBlockVector`], [`IntegerBlockVector`], ...)
//! state what kind of vector the block is, so a `V: FloatBlockVector` bound
//! gives `V::Block: FloatVector` with nothing restated. They are blanket
//! implemented.

use generic_array::{ArrayLength, GenericArray, typenum::U1};

use crate::{
    Mask, Vector,
    register::{BlockLanes, BlockRegister, Storage, SwizzleIndices},
};

use super::{
    BitshiftVector, BitwiseVector, FloatVector, FloatVectorWithBits, GenericVector, IntegerVector, NumericVector,
    SignedIntegerVector, SignedVector, UnsignedIntegerVector,
};

/// A vector viewed as [`BLOCKS`](Self::BLOCKS) consecutive 16-byte blocks of
/// type [`Block`](Self::Block), lowest lanes first.
///
/// A vector smaller than 16 bytes (the scalar backend's 1-lane `xN` vectors)
/// is one partial block, `Block = Self`. The 8- and 12-byte `x2`/`x3` vectors
/// have no block structure and do not implement this trait.
///
/// Block index `K` must be below `BLOCKS`. Debug builds assert it, release
/// builds take it modulo `BLOCKS`. The check is not a compile-time assert so
/// that `if const { V::BLOCKS == 4 } { v.extract_block::<3>() }` ladders
/// compile for every `V`: rustc const-evaluates items mentioned in a dead
/// `if const` arm too.
pub trait BlockVector: GenericVector {
    /// One 16-byte block of this vector, with the same element type.
    type Block: BlockVector<Element = Self::Element, Block = Self::Block, Blocks = U1>;

    /// Number of blocks, as a typenum.
    type Blocks: ArrayLength;

    /// Number of blocks.
    const BLOCKS: usize;

    /// Lanes per block.
    const BLOCK_LANES: usize = <Self::Block as GenericVector>::LANES;

    /// Block `K`.
    fn extract_block<const K: usize>(self) -> Self::Block;

    /// This vector with block `K` replaced by `block`.
    fn insert_block<const K: usize>(self, block: Self::Block) -> Self;

    /// `block` repeated into every block.
    fn broadcast_block(block: Self::Block) -> Self;

    /// All blocks, lowest first.
    fn to_blocks(self) -> GenericArray<Self::Block, Self::Blocks>;

    /// Inverse of [`to_blocks`](Self::to_blocks).
    fn from_blocks(blocks: GenericArray<Self::Block, Self::Blocks>) -> Self;

    /// The lanes of `mask` covering block `K`.
    fn extract_block_mask<const K: usize>(mask: Self::Mask) -> <Self::Block as GenericVector>::Mask;

    /// `mask` with the lanes of block `K` replaced by `block`.
    fn insert_block_mask<const K: usize>(mask: Self::Mask, block: <Self::Block as GenericVector>::Mask) -> Self::Mask;

    /// The block mask `block` repeated into every block.
    fn broadcast_block_mask(block: <Self::Block as GenericVector>::Mask) -> Self::Mask;

    /// Permute the lanes of every block by the same one-block table `I`
    /// (indices `0..BLOCK_LANES`, out of range is a compile error). See
    /// [`swizzle_in_blocks!`](crate::swizzle_in_blocks).
    fn permute_in_blocks_const<I: SwizzleIndices<<Self::Block as GenericVector>::Lanes>>(self) -> Self;

    /// Shuffle every block pair of `self` and `other` by the same two-block
    /// table `I`: indices `0..BLOCK_LANES` pick from `self`'s block,
    /// `BLOCK_LANES..2*BLOCK_LANES` from `other`'s.
    fn shuffle_in_blocks_const<I: SwizzleIndices<<Self::Block as GenericVector>::Lanes>>(self, other: Self) -> Self;

    /// Interleave the lower halves of each block pair, `[a0, b0, a1, b1, ..]`
    /// per block (x86 `unpcklps`). Unlike [`Interleave`](super::Interleave),
    /// no lanes cross blocks.
    fn interleave_lower_in_blocks(self, other: Self) -> Self;

    /// Interleave the upper halves of each block pair (x86 `unpckhps`).
    fn interleave_upper_in_blocks(self, other: Self) -> Self;

    /// Block `k` from `other` where bit `k` of `PICK` is set, else from `self`.
    fn select_blocks<const PICK: u32>(self, other: Self) -> Self;
}

#[thermite_macros::inline_always]
impl<R: BlockRegister> BlockVector for Vector<R> {
    type Block = Vector<R::Block>;
    type Blocks = R::Blocks;

    const BLOCKS: usize = R::BLOCKS;

    fn extract_block<const K: usize>(self) -> Vector<R::Block> {
        debug_assert!(K < R::BLOCKS, "block index out of range");

        Vector(R::extract_block::<K>(self.0))
    }

    fn insert_block<const K: usize>(self, block: Vector<R::Block>) -> Self {
        debug_assert!(K < R::BLOCKS, "block index out of range");

        Vector(R::insert_block::<K>(self.0, block.0))
    }

    fn broadcast_block(block: Vector<R::Block>) -> Self {
        Vector(R::broadcast_block(block.0))
    }

    fn to_blocks(self) -> GenericArray<Vector<R::Block>, R::Blocks> {
        // SAFETY: `Vector` is `repr(transparent)` over its storage.
        unsafe { generic_array::const_transmute::<GenericArray<Storage<R::Block>, R::Blocks>, _>(R::to_blocks(self.0)) }
    }

    fn from_blocks(blocks: GenericArray<Vector<R::Block>, R::Blocks>) -> Self {
        // SAFETY: `Vector` is `repr(transparent)` over its storage.
        Vector(R::from_blocks(unsafe {
            generic_array::const_transmute::<_, GenericArray<Storage<R::Block>, R::Blocks>>(blocks)
        }))
    }

    fn extract_block_mask<const K: usize>(mask: Mask<R>) -> Mask<R::Block> {
        debug_assert!(K < R::BLOCKS, "block index out of range");

        Mask(R::extract_block_mask::<K>(mask.0))
    }

    fn insert_block_mask<const K: usize>(mask: Mask<R>, block: Mask<R::Block>) -> Mask<R> {
        debug_assert!(K < R::BLOCKS, "block index out of range");

        Mask(R::insert_block_mask::<K>(mask.0, block.0))
    }

    fn broadcast_block_mask(block: Mask<R::Block>) -> Mask<R> {
        Mask(R::broadcast_block_mask(block.0))
    }

    fn permute_in_blocks_const<I: SwizzleIndices<BlockLanes<R>>>(self) -> Self {
        Vector(R::permute_in_blocks_const::<I>(self.0))
    }

    fn shuffle_in_blocks_const<I: SwizzleIndices<BlockLanes<R>>>(self, other: Self) -> Self {
        Vector(R::shuffle_in_blocks_const::<I>(self.0, other.0))
    }

    fn interleave_lower_in_blocks(self, other: Self) -> Self {
        Vector(R::interleave_lower_in_blocks(self.0, other.0))
    }

    fn interleave_upper_in_blocks(self, other: Self) -> Self {
        Vector(R::interleave_upper_in_blocks(self.0, other.0))
    }

    fn select_blocks<const PICK: u32>(self, other: Self) -> Self {
        Vector(R::select_blocks::<PICK>(self.0, other.0))
    }
}

/// [`swizzle!`](crate::swizzle) within every 16-byte block: the same
/// one-block table applied to each block of a [`BlockVector`].
///
/// `swizzle_in_blocks!(v, [1, 0, 3, 2])` permutes within each block (indices
/// `0..BLOCK_LANES`). `swizzle_in_blocks!(a, b, [0, 4, 1, 5])` picks from the
/// matching blocks of `a` (`0..BLOCK_LANES`) and `b`
/// (`BLOCK_LANES..2*BLOCK_LANES`). The table length must equal
/// `BLOCK_LANES`. Both length and range are checked at compile time.
#[macro_export]
macro_rules! swizzle_in_blocks {
    ($a:expr, $b:expr, [$($i:expr),* $(,)?]) => {{
        #[inline(always)]
        fn __do_swizzle_in_blocks2<V: $crate::vector::BlockVector>(a: V, b: V) -> V {
            use $crate::{swizzle::SwizzleIndices, generic_array::{GenericArray, ArrayLength, typenum::Unsigned}};

            struct Indices<N: ArrayLength>(core::marker::PhantomData<N>);

            impl<N: ArrayLength> SwizzleIndices<N> for Indices<N> {
                const INDICES: GenericArray<u32, N> = const {
                    let idxs = [$($i),*];
                    assert!(N::USIZE == idxs.len(), "table length must equal the block's lane count");
                    unsafe { $crate::generic_array::const_transmute::<_, GenericArray<u32, N>>(idxs) }
                };
            }

            a.shuffle_in_blocks_const::<Indices<<V::Block as $crate::vector::GenericVector>::Lanes>>(b)
        }

        __do_swizzle_in_blocks2($a, $b)
    }};

    ($a:expr, [$($i:expr),* $(,)?]) => {{
        #[inline(always)]
        fn __do_swizzle_in_blocks1<V: $crate::vector::BlockVector>(a: V) -> V {
            use $crate::{swizzle::SwizzleIndices, generic_array::{GenericArray, ArrayLength, typenum::Unsigned}};

            struct Indices<N: ArrayLength>(core::marker::PhantomData<N>);

            impl<N: ArrayLength> SwizzleIndices<N> for Indices<N> {
                const INDICES: GenericArray<u32, N> = const {
                    let idxs = [$($i),*];
                    assert!(N::USIZE == idxs.len(), "table length must equal the block's lane count");
                    unsafe { $crate::generic_array::const_transmute::<_, GenericArray<u32, N>>(idxs) }
                };
            }

            a.permute_in_blocks_const::<Indices<<V::Block as $crate::vector::GenericVector>::Lanes>>()
        }

        __do_swizzle_in_blocks1($a)
    }};
}

macro_rules! decl_block_subtraits {
    ($(
        $(#[$meta:meta])*
        $name:ident: $parent:ident + $kind:ident;
    )*) => {$(
        $(#[$meta])*
        pub trait $name: $parent<Block: $kind> + $kind {}

        impl<V> $name for V where V: $parent<Block: $kind> + $kind {}
    )*};
}

decl_block_subtraits! {
    /// A [`BlockVector`] whose block is a [`BitwiseVector`].
    BitwiseBlockVector: BlockVector + BitwiseVector;
    /// A [`BlockVector`] whose block is a [`BitshiftVector`].
    BitshiftBlockVector: BitwiseBlockVector + BitshiftVector;
    /// A [`BlockVector`] whose block is a [`NumericVector`].
    NumericBlockVector: BlockVector + NumericVector;
    /// A [`BlockVector`] whose block is a [`SignedVector`].
    SignedBlockVector: NumericBlockVector + SignedVector;
    /// A [`BlockVector`] whose block is a [`FloatVector`].
    FloatBlockVector: SignedBlockVector + FloatVector;
    /// A [`BlockVector`] whose block is an [`IntegerVector`].
    IntegerBlockVector: NumericBlockVector + IntegerVector;
    /// A [`BlockVector`] whose block is a [`SignedIntegerVector`].
    SignedIntegerBlockVector: IntegerBlockVector + SignedIntegerVector;
    /// A [`BlockVector`] whose block is an [`UnsignedIntegerVector`].
    UnsignedIntegerBlockVector: IntegerBlockVector + UnsignedIntegerVector;
}

/// A [`FloatBlockVector`] whose block is a [`FloatVectorWithBits`], with block
/// views that agree: the blocks of [`Bits`](FloatVectorWithBits::Bits) are
/// the bits of the blocks, so `v.into_bits().extract_block::<K>()` and
/// `v.extract_block::<K>().into_bits()` have the same type.
pub trait FloatBlockVectorWithBits:
    FloatBlockVector<Block: FloatVectorWithBits>
    + FloatVectorWithBits<
        Bits: UnsignedIntegerBlockVector<Block = <Self::Block as FloatVectorWithBits>::Bits>,
        SignedBits: SignedIntegerBlockVector<Block = <Self::Block as FloatVectorWithBits>::SignedBits>,
    >
{
}

impl<V> FloatBlockVectorWithBits for V where
    V: FloatBlockVector<Block: FloatVectorWithBits>
        + FloatVectorWithBits<
            Bits: UnsignedIntegerBlockVector<Block = <V::Block as FloatVectorWithBits>::Bits>,
            SignedBits: SignedIntegerBlockVector<Block = <V::Block as FloatVectorWithBits>::SignedBits>,
        >
{
}
