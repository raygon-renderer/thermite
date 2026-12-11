//! ISA capability traits and the SIMD type-name lattice.
//!
//! This module defines the trait stack that names every concrete register
//! and vector type a backend provides, plus the `Vector<...>` type aliases
//! that map "I want an `f32x8` on whatever backend `S` is" to the right
//! concrete type. Most users only ever interact with the type aliases; the
//! traits are mainly building blocks for backends and for generic library
//! code that needs to spell out the relationships between register widths
//! and element types.
//!
//! # The ISA stack
//!
//! ```text
//! HasIsa            -- announces which `InstructionSet` a backend targets, and
//!   |                  names the backend type itself as `Native`
//!   |
//! NativeIsa         -- adds register count, native 32/64-bit widths, alignment,
//!   |                  and the `enable_denormals` / `zeroupper` knobs
//! NativeSimd        -- names the "native-width" register for every element
//!   |                  type: `f32xN`, `i32xN`, `u32xN`, `f64xN`, `i64xN`,
//!   |                  `u64xN`, `i16xN`, `u16xN`, `i8xN`, `u8xN`
//! Simd              -- names every fixed-width register type from x1 to x32,
//!   |                  for every element type, plus usize/isize from x2 up
//! SizedSimd<F,I,U>  -- one element family at a time (32-bit OR 64-bit), with
//!   |                  short names: `fxN`, `ixN`, `uxN`, `fx2`, `fx4`, ...
//! FloatSimd<F>      -- like SizedSimd, but inferred from the float type alone
//! ```
//!
//! [`Simd3A`] and [`Simd3`] are extensions on top of [`Simd`] that add 3-lane
//! register types (`f32x3A` for "alpha-padded" 3-in-4 storage, `f32x3` for
//! true 3-lane representations on backends that have them, such as GPUs).
//!
//! # The slots
//!
//! A slot is an associated type named `{element}x{lanes}`:
//!
//! | Trait | Slots |
//! |---|---|
//! | [`Simd`] | every element (`f32`, `i32`, `u32`, `f64`, `i64`, `u64`, `i16`, `u16`, `i8`, `u8`) at 1, 2, 4, 8, 16 and 32 lanes; `usize`/`isize` at 2 to 32 |
//! | [`NativeSimd`] | every element at the backend's widest width, `{element}xN` |
//! | [`Simd3A`], [`Simd3`] | the 32/64-bit elements and `usize`/`isize` at 3 lanes: `f32x3A`, `f32x3` |
//! | [`SizedSimd`] | one element width, `fx{lanes}` / `ix{lanes}` / `ux{lanes}` and `fxN` / `ixN` / `uxN` |
//! | [`FixedWidthSimd<Width>`](FixedWidthSimd) | the 32/64-bit elements and `usize`/`isize` at a type-level lane count, `{element}xN` |
//!
//! Every slot states, as bounds, what it can do with the other slots: casts to every
//! other element at the same lane count, concatenation from the slot half its size,
//! gather indices, and for the integer slots the lane-narrowing ops (widening
//! multiply, dot-accumulate, sum of absolute differences). So code generic over
//! `S: Simd` can use those relationships without restating them.
//!
//! The slots and their bounds are not written out in this file. The
//! `thermite_macros::simd_grid!` invocations below generate them, and the blanket
//! impls, from one table of elements and lane counts. The documentation of each
//! trait lists the result, one associated type per slot.
//!
//! A backend implements [`Simd`] by naming the registers it has. A slot wider than its
//! widest register is an [`ArrayRegister`](crate::register::array::ArrayRegister) of
//! that register.
//!
//! # The Vector mirror
//!
//! Each `*Simd` trait above has a `*Vectors` companion that exposes the same
//! types as `Vector<...>` rather than raw registers. The `*WithRegisters`
//! marker companions on top of that bridge the two layers, so generic code
//! can move between [`Vector`] and its underlying register without losing
//! associated-type information:
//!
//! ```text
//! NativeSimdVectors -> NativeSimdVectorsWithRegisters
//! SimdVectors       -> SimdVectorsWithRegisters
//! Simd3AVectors     -> Simd3AVectorsWithRegisters
//! Simd3Vectors      -> Simd3VectorsWithRegisters
//! ```
//!
//! # Type aliases
//!
//! The free `pub type f32x4<S> = Vector<<S as Simd>::f32x4>;` aliases and
//! their friends name a vector for a backend `S`. Write the code generic over
//! `S: Simd` and let [`dispatch_dyn!`](crate::dispatch_dyn) choose `S` at
//! runtime from the host CPU, running the body compiled for that backend:
//!
//! ```rust
//! use thermite::prelude::*;
//! use thermite::simd::{Simd, f32x4};
//!
//! let xs: &[f32] = &[1.0, 2.0, 3.0, 4.0];
//!
//! let total = thermite::dispatch_dyn!(for<S: Simd> |xs: &[f32]| -> f32 {
//!     f32x4::<S>::from_slice(xs).sum_elements()
//! });
//!
//! assert_eq!(total, 10.0);
//! ```
//!
//! Naming a concrete backend instead (`f32x4<X86V3>`) skips that runtime
//! choice: it always emits that backend's instructions, so it is only for code
//! that already knows the target supports them.

#![allow(non_camel_case_types)]

use core::{hash::Hash, marker::PhantomData};

use generic_array::{
    ArrayLength,
    typenum::{U1, U2, U3, U4, U8, U16, U32},
};

use crate::{
    Vector,
    element::{FloatElementWithBits, ISize, USize},
    isa::InstructionSet,
    register::{
        BitCastRegister, BlockRegister, CastRegister, ConcatRegister, ExtendRegister, FloatRegister,
        FullyInteroperable, IndexableRegister, Lanes, LinAlg3Register, LinAlg4Register, PackedFloatRegister, Register,
        Sad16Register, Sad32Register, Sad64Register, SignedIntegerRegister, UnsignedIntegerRegister,
        WideningMulRegister, DotAddRegister,
        reduced::ReducedRegister,
        well_formed::{
            WellFormedFloatElement, WellFormedFloatRegister, WellFormedSignedIntegerElement,
            WellFormedSignedIntegerRegister, WellFormedUnsignedIntegerElement, WellFormedUnsignedIntegerRegister,
        },
    },
};

/// Zero-sized type with a `repr(align(16))`. Used as a field marker to force
/// a containing struct up to 16-byte alignment without occupying any bytes
/// of its own. Picked by backends whose native vectors live in 128-bit
/// registers (SSE, NEON).
#[doc(hidden)]
#[repr(align(16))]
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Align16;

/// Zero-sized type with a `repr(align(32))`. Used as a field marker to force
/// 32-byte alignment for containers of 256-bit registers (AVX/AVX2).
#[doc(hidden)]
#[repr(align(32))]
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Align32;

/// Zero-sized type with a `repr(align(64))`. Used as a field marker to force
/// 64-byte alignment for containers of 512-bit registers (AVX-512).
#[doc(hidden)]
#[repr(align(64))]
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Align64;

/// Root of the ISA trait stack: every type that can be traced back to a
/// backend advertises which [`InstructionSet`] it targets via this trait.
///
/// Implementors include the per-tier x86 types (`X86V1`/`X86V2`/`X86V3`),
/// the `Scalar` fallback backend, `SPIRV`, and the WASM backend, but also
/// every register ([`CoreRegister`](crate::register::CoreRegister) requires
/// `HasIsa`, so `#[thermite::dispatch(R)]` works over bare register types)
/// and every [`Vector`] and composite vector type ([`GenericVector`] requires
/// `HasIsa`). The `dispatch!` macro reads [`ISA`](Self::ISA) to pick the
/// right specialization at runtime.
///
/// [`Native`](Self::Native) additionally names the backend type itself, so
/// generic code holding only a vector can reach the per-ISA properties on
/// [`NativeIsa`] (register count, native lane widths, the
/// [`NativeAlignment`](NativeIsa::NativeAlignment) marker, `prefetch`, and
/// the denormal toggles) without threading a separate `S: Simd` parameter.
///
/// # `Native` describes the value, not the host
///
/// `Native` answers "what executes *this* vector", which is not always the
/// machine you are running on. A sub-native slot such as `i16x2<S>` is an
/// [`ArrayRegister`](crate::register::array::ArrayRegister) of scalar lanes on every
/// backend, so its `Native` is `Scalar` even on an AVX2 host. That is correct
/// for the vector, but not the host's register budget. Tuning
/// decisions that are about the *machine* (unroll factors, register
/// pressure) should still read the dispatched `S`, not `V::Native`.
///
/// # Safety
///
/// `#[thermite::dispatch]` trusts [`ISA`](Self::ISA) without checking it. The
/// implementor guarantees that:
///
/// - `ISA` is `Scalar`, `Unknown { .. }`, or a variant this build compiles a
///   dispatch backend for. Any other variant reaches an `unreachable_unchecked`.
/// - Code using this type only runs on hardware that supports `ISA`, since the
///   dispatched body is compiled with that ISA's target features enabled.
///
/// Forwarding the `Native`/`ISA` of a type that already implements `HasIsa`,
/// as [`Vector`] and the composite vector types do, upholds both.
pub unsafe trait HasIsa {
    /// The backend this type executes on.
    ///
    /// Backend types name themselves (`type Native = Self`); registers name
    /// the backend that owns them; [`Vector`] and the composite vector types
    /// forward their inner register's. Emulated registers forward the
    /// register they are built from, so an `ArrayRegister<F32x4V1, 2>` still
    /// reports `X86V1` while an `ArrayRegister<i16, 2>` reports `Scalar`.
    ///
    /// Bounded by [`Simd`], so any type with an ISA can name that ISA's
    /// registers at every width without a separate backend parameter:
    /// `f32x1<V::Native>` is the tiered 1-lane sibling of a `V: FloatVector`,
    /// `<V::Native as Simd>::f32x4` its 4-lane one.
    type Native: Simd;

    /// The instruction set this backend implements.
    ///
    /// Defaults to the ISA of [`Native`](Self::Native), which is correct for
    /// everything except the backend types themselves. Their `Native` is
    /// `Self`, so they must state it explicitly or the default would recurse.
    const ISA: InstructionSet = <Self::Native as HasIsa>::ISA;
}

/// Properties of a runnable native ISA: register count, native widths,
/// alignment marker, and the CPU-state toggles ([`disable_denormals`](Self::disable_denormals),
/// [`enable_denormals`](Self::enable_denormals), [`zeroupper`](Self::zeroupper)).
///
/// Every concrete backend type that can actually execute SIMD code
/// implements this. The `Scalar` backend implements it with `U1` widths so
/// generic code can be written uniformly.
#[rustfmt::skip]
pub trait NativeIsa: HasIsa + core::fmt::Debug + Clone + Copy + PartialEq + Eq + Hash {
    /// Number of architectural SIMD registers the ISA exposes. For example,
    /// `U8` for legacy SSE (xmm0-xmm7), `U16` for SSE4.2/AVX2, `U32` for
    /// AVX-512. Used by some inlining heuristics in `transform::map_inplace`.
    type Registers: ArrayLength;

    /// Lane count of the widest natively-supported 32-bit-element register.
    /// `U4` on SSE (128 bits), `U8` on AVX2 (256 bits), `U16` on AVX-512.
    type Native32Width: Lanes;

    /// Lane count of the widest natively-supported 64-bit-element register.
    /// `U2` on SSE, `U4` on AVX2, `U8` on AVX-512.
    type Native64Width: Lanes;

    /// Lane count of the widest natively-supported 16-bit-element register: `U8` on
    /// SSE-class backends (128-bit) and WASM, `U16` on AVX2 (256-bit), `U32` on a future
    /// AVX-512 backend (512-bit).
    type Native16Width: Lanes;

    /// Lane count of the widest natively-supported 8-bit-element register: `U16` on
    /// SSE-class backends (128-bit) and WASM, `U32` on AVX2 (256-bit), `U64` on a future
    /// AVX-512 backend (512-bit).
    type Native8Width: Lanes;

    /// Opaque type with the minimum required alignment for native SIMD types.
    ///
    /// Include this as a field in structs that contain native SIMD types to ensure
    /// proper alignment of the containing struct.
    ///
    /// Because this cannot be instantiated easier (despite the `Default` impl),
    /// I'd recommend using a zero-length array of this type, like `[<S as NativeSimd>::NativeAlignment; 0]`,
    /// then it's easy to construct with `[]` and it doesn't take up any real space in the struct.
    ///
    /// You may also want `#[repr(C)]` to ensure the order of the fields is preserved. Note that only the first field
    /// is guaranteed to have the correct alignment, so the SIMD fields should be placed first in the struct, before any other fields.
    type NativeAlignment: Sized + Default + Copy + Ord + Hash + Send + Sync + Unpin + core::panic::UnwindSafe + core::panic::RefUnwindSafe + core::fmt::Debug + 'static;

    /// Attempt to disable slow subnormal/denormal fallback handling on the current ISA.
    /// This will try to set the behavior such that denormal values are flushed to zero,
    /// both as input and as output.
    ///
    /// This will return `Err` if disabling denormals isn't supported in software, and
    /// upon success will return `Ok(was_enabled)`, indicating if denormals
    /// were previously enabled.
    ///
    /// NOTE: x86 has two flags for this (MXCSR DAZ and FTZ), but this method will treat
    /// them as one. On aarch64 it sets FPCR.FZ, plus FPCR.FZ16 (half precision) when the
    /// CPU has FEAT_FP16.
    ///
    /// # Safety
    ///
    /// This may modify low-level CPU registers that control the behavior of the entire
    /// thread. Use with caution.
    unsafe fn disable_denormals() -> Result<bool, UnsupportedError> { Err(UnsupportedError) }

    /// Attempt to enable subnormal/denormal handling on the current ISA. This will
    /// try to set the behavior such that denormal values are correctly handled,
    /// even at massive performance costs.
    ///
    /// This will return `Err` if enabling denormals isn't supported in software.
    ///
    /// NOTE: x86 has two flags for this, but this method will treat them as one.
    ///
    /// # Safety
    ///
    /// This may modify low-level CPU registers that control the behavior of the
    /// entire thread. Use with caution.
    unsafe fn enable_denormals() -> Result<(), UnsupportedError> { Err(UnsupportedError) }

    /// Whether [`prefetch`](Self::prefetch) issues a real instruction on this backend.
    /// `false` means it compiles away to nothing (wasm, SPIR-V, or any host without a
    /// software-prefetch hint), so callers can `if const { S::HAS_PREFETCH }` around
    /// address arithmetic that only exists to feed it.
    const HAS_PREFETCH: bool = false;

    /// Hint that the cache line containing `ptr` should be fetched into cache now,
    /// ahead of the access that will actually need it. This is the usual way to overlap
    /// a DRAM miss with useful work (walk a pointer chase, prefetch the _next_ node
    /// while decoding the current one).
    ///
    /// `LOCALITY` says how long the line is worth keeping, following the LLVM /
    /// `__builtin_prefetch` convention: `0` = none (streaming, evict ASAP), `1` = low,
    /// `2` = moderate, `3` = high (keep it in every cache level). Anything outside
    /// `0..=3` is a compile error. `WRITE` is `true` when the line is about to be
    /// written, so the hardware can fetch it in an exclusive state and skip the later
    /// read-for-ownership; backends with no write form use the read form instead.
    ///
    /// | `LOCALITY` | x86 (read / write) | aarch64 (read / write) |
    /// |---|---|---|
    /// | 3 | `prefetcht0` / `prefetchw` | `prfm pldl1keep` / `prfm pstl1keep` |
    /// | 2 | `prefetcht1` / `prefetchw`(t1) | `prfm pldl2keep` / `prfm pstl2keep` |
    /// | 1 | `prefetcht2` / `prefetchw`(t1) | `prfm pldl3keep` / `prfm pstl3keep` |
    /// | 0 | `prefetchnta` | `prfm pldl1strm` / `prfm pstl1strm` |
    ///
    /// (The x86 write forms need `prfchw`/`prefetchwt1` enabled; without them LLVM
    /// lowers them back to the read form, which is fine for a hint.)
    ///
    /// This is safe for **any** pointer (dangling, null, unaligned or far out of
    /// bounds), because a prefetch never dereferences the address and cannot fault.
    /// Branchless address arithmetic is therefore fine and preferred:
    ///
    /// ```
    /// use thermite::backend::scalar::Scalar;
    /// use thermite::simd::NativeIsa;
    ///
    /// let data = [0u32; 64];
    /// let next = data.as_ptr().wrapping_add(16); // no bounds check needed
    /// Scalar::prefetch::<3, false>(next.cast());
    /// ```
    ///
    /// The default is a no-op, like every other capability on this trait: a backend
    /// opts in by routing to `arch::prefetch` (see [`crate::backend::prefetch`] for
    /// the per-target lowering).
    #[inline(always)]
    fn prefetch<const LOCALITY: u8, const WRITE: bool>(ptr: *const u8) {
        const { assert!(LOCALITY <= 3, "prefetch LOCALITY must be 0 (non-temporal) ..= 3 (keep in every cache level)") };
        let _ = ptr;
    }

    /// If supported, zero out the upper parts of all SIMD registers. Not all architectures
    /// support this, and will return `false` if not, otherwise `true` if it succeeded.
    ///
    /// # Safety
    ///
    /// This is a hardware intrinsic that will intentionally destroy parts of all SIMD
    /// registers. Generally don't use this unless you know exactly what you're doing.
    unsafe fn zeroupper() -> bool { false }
}

/// Returned by [`NativeIsa::disable_denormals`] / [`NativeIsa::enable_denormals`]
/// when the backend has no way to influence the denormal flag (for example, under
/// WASM, or the `Scalar` backend on a target other than x86 or aarch64).
pub struct UnsupportedError;

/// RAII guard for temporarily disabling denormals at the CPU level.
///
/// Construct one at the start of a region that is performance-sensitive to
/// subnormal inputs, perform the work, and let it drop at the end of the
/// scope, where `Drop` restores the previous flag state. If the backend
/// did not support disabling denormals in the first place, the guard
/// becomes a no-op (you can check with [`is_disabled`](Self::is_disabled)).
///
/// ```ignore
/// // Safety: we are not relying on subnormal-aware float behavior here.
/// let _guard = unsafe { DisableDenormals::<S>::disable_denormals() };
/// hot_loop(data);
/// // guard drops here, restoring the previous state
/// ```
pub struct DisableDenormals<S: NativeIsa>(Result<bool, UnsupportedError>, PhantomData<S>);

impl<S: NativeIsa> DisableDenormals<S> {
    /// # Safety
    ///
    /// See [`NativeIsa::disable_denormals`]
    #[inline(always)]
    #[allow(clippy::self_named_constructors)]
    pub unsafe fn disable_denormals() -> Self {
        unsafe { Self(S::disable_denormals(), PhantomData) }
    }

    /// Returns true if denormals were previously enabled before disabling them.
    #[inline(always)]
    pub fn was_enabled(&self) -> bool {
        matches!(self.0, Ok(true))
    }

    /// Returns true if denormals are currently disabled. (i.e. if the disabling was successful)
    #[inline(always)]
    pub fn is_disabled(&self) -> bool {
        self.0.is_ok()
    }
}

impl<S: NativeIsa> Drop for DisableDenormals<S> {
    #[inline(always)]
    fn drop(&mut self) {
        if let Ok(true) = self.0 {
            unsafe { _ = S::enable_denormals() };
        }
    }
}

thermite_macros::simd_grid! {
    /// Names the "native-width" register types of an ISA.
    ///
    /// The `f32xN`/`i32xN`/`u32xN` group is sized to
    /// [`NativeIsa::Native32Width`]; the `f64xN`/`i64xN`/`u64xN` group to
    /// [`NativeIsa::Native64Width`]. These are the register types where the
    /// backend's hardware is most directly expressed (256-bit on AVX2, 128-bit
    /// on SSE, 1-lane on Scalar/SPIR-V), so generic code that wants to follow
    /// the host's natural width should bind to these. Additional native
    /// element families may be added in the future without breaking existing
    /// implementors.
    ///
    /// Use [`Simd`] when you need a specific width by name instead.
    pub trait NativeSimd: NativeIsa {}
}

/// Helper traits bundling several register / vector relationships into one
/// bound, so trait-heavy signatures elsewhere stay readable.
///
/// These are auto-implemented for any type that satisfies their component
/// bounds; you never implement them by hand, you just write them in `where`
/// clauses.
pub mod helpers {
    use super::*;

    /// Bundle: a register that accepts `usize`-, `u32`- and `u64`-typed index
    /// registers, and `isize`-, `i32`- and `i64`-typed offset registers, of the
    /// same lane count for gather/scatter.
    ///
    /// Used as a single
    /// `IndexedBy<S::usizex4, S::u32x4, S::u64x4, S::isizex4, S::i32x4, S::i64x4>`
    /// bound on e.g. an `f32x4` register, rather than six separate
    /// `IndexableRegister<...>` bounds.
    pub trait IndexedBy<
        USIZE: UnsignedIntegerRegister<Lanes = Self::Lanes>,
        U32: UnsignedIntegerRegister<Lanes = Self::Lanes>,
        U64: UnsignedIntegerRegister<Lanes = Self::Lanes>,
        ISIZE: SignedIntegerRegister<Lanes = Self::Lanes>,
        I32: SignedIntegerRegister<Lanes = Self::Lanes>,
        I64: SignedIntegerRegister<Lanes = Self::Lanes>,
    >:
        Register
        + IndexableRegister<USIZE>
        + IndexableRegister<U32>
        + IndexableRegister<U64>
        + IndexableRegister<ISIZE>
        + IndexableRegister<I32>
        + IndexableRegister<I64>
    {
    }

    impl<
        USIZE: UnsignedIntegerRegister<Lanes = Self::Lanes>,
        U32: UnsignedIntegerRegister<Lanes = Self::Lanes>,
        U64: UnsignedIntegerRegister<Lanes = Self::Lanes>,
        ISIZE: SignedIntegerRegister<Lanes = Self::Lanes>,
        I32: SignedIntegerRegister<Lanes = Self::Lanes>,
        I64: SignedIntegerRegister<Lanes = Self::Lanes>,
        R,
    > IndexedBy<USIZE, U32, U64, ISIZE, I32, I64> for R
    where
        R: Register
            + IndexableRegister<USIZE>
            + IndexableRegister<U32>
            + IndexableRegister<U64>
            + IndexableRegister<ISIZE>
            + IndexableRegister<I32>
            + IndexableRegister<I64>,
    {
    }

    /// Bundle: a register that can be zero-extended from `FROM`, including
    /// its mask type. Used to chain register-width promotions through
    /// generic code without re-stating the mask bound at every level.
    pub trait FullExtendRegister<FROM: Register>:
        Register<Mask: ExtendRegister<FROM::Mask>> + ExtendRegister<FROM>
    {
    }

    /// Bundle: a register that is the concatenation of two `HALF` registers,
    /// including its mask type. Implies [`FullExtendRegister`] and
    /// [`ConcatRegister`], so a single bound covers both halves-into-whole
    /// and whole-into-halves moves.
    pub trait FullConcatRegister<HALF: Register>:
        Register<Mask: ConcatRegister<HALF::Mask>> + FullExtendRegister<HALF> + ConcatRegister<HALF>
    {
    }

    impl<R: Register, F: Register> FullExtendRegister<F> for R where
        R: Register<Mask: ExtendRegister<F::Mask>> + ExtendRegister<F>
    {
    }
    impl<R: Register, H: Register> FullConcatRegister<H> for R where
        R: Register<Mask: ConcatRegister<H::Mask>> + FullExtendRegister<H> + ConcatRegister<H>
    {
    }

    use crate::element::float::spec::{Bf16, Fp8E4M3, Fp8E5M2, Fp16, Fp16Fast};

    /// Bundle: a `u16` register that transcodes all three 16-bit float formats ([`Fp16`],
    /// [`Fp16Fast`], and [`Bf16`]) to and from the `f32` register `F` (same lane count). A single
    /// `PackedF16Register<S::f32xK>` bound on a `u16xK` slot replaces three separate
    /// `PackedFloatRegister<{Fp16,Fp16Fast,Bf16}, ...>` bounds. Blanket-implemented, so any
    /// register carrying all three (the generic defaults, or F16C hardware overrides) satisfies it
    /// automatically.
    pub trait PackedF16Register<F>:
        PackedFloatRegister<Fp16, F> + PackedFloatRegister<Fp16Fast, F> + PackedFloatRegister<Bf16, F>
    where
        F: FloatRegister<Element = f32, Lanes = Self::Lanes, Bits: CastRegister<Self>>,
    {
    }

    impl<R, F> PackedF16Register<F> for R
    where
        F: FloatRegister<Element = f32, Lanes = R::Lanes, Bits: CastRegister<R>>,
        R: PackedFloatRegister<Fp16, F> + PackedFloatRegister<Fp16Fast, F> + PackedFloatRegister<Bf16, F>,
    {
    }

    /// Vector-level mirror of [`PackedF16Register`]: a `u16` vector that transcodes all three
    /// 16-bit float formats ([`Fp16`], [`Fp16Fast`], and [`Bf16`]) to and from the `f32` vector
    /// `F`. A single `PackedF16Vector<S::f32xK>` bound on a `u16xK` vector slot replaces three
    /// separate `PackedFloatVector<{Fp16,Fp16Fast,Bf16}, ...>` bounds. Blanket-implemented.
    pub trait PackedF16Vector<F>:
        PackedFloatVector<Fp16, F> + PackedFloatVector<Fp16Fast, F> + PackedFloatVector<Bf16, F>
    {
    }

    impl<V, F> PackedF16Vector<F> for V where
        V: PackedFloatVector<Fp16, F> + PackedFloatVector<Fp16Fast, F> + PackedFloatVector<Bf16, F>
    {
    }

    /// Bundle: a `u8` register that transcodes both fp8 formats (OCP [`Fp8E4M3`] and [`Fp8E5M2`])
    /// to and from the `f32` register `F` (same lane count). A single `PackedF8Register<S::f32xK>`
    /// bound on a `u8xK` slot replaces two `PackedFloatRegister<{Fp8E4M3,Fp8E5M2}, ...>` bounds.
    /// Blanket-implemented; fp8 has no hardware transcoder, so every backend's `u8` registers
    /// satisfy it via the generic branchless defaults.
    pub trait PackedF8Register<F>: PackedFloatRegister<Fp8E4M3, F> + PackedFloatRegister<Fp8E5M2, F>
    where
        F: FloatRegister<Element = f32, Lanes = Self::Lanes, Bits: CastRegister<Self>>,
    {
    }

    impl<R, F> PackedF8Register<F> for R
    where
        F: FloatRegister<Element = f32, Lanes = R::Lanes, Bits: CastRegister<R>>,
        R: PackedFloatRegister<Fp8E4M3, F> + PackedFloatRegister<Fp8E5M2, F>,
    {
    }

    /// Vector-level mirror of [`PackedF8Register`]: a `u8` vector that transcodes both fp8 formats
    /// to and from the `f32` vector `F`. Blanket-implemented.
    pub trait PackedF8Vector<F>: PackedFloatVector<Fp8E4M3, F> + PackedFloatVector<Fp8E5M2, F> {}

    impl<V, F> PackedF8Vector<F> for V where V: PackedFloatVector<Fp8E4M3, F> + PackedFloatVector<Fp8E5M2, F> {}

    /// Vector-level mirror of [`IndexedBy`]: a vector that accepts `usize`-,
    /// `u32`- and `u64`-typed index vectors and `isize`-, `i32`- and
    /// `i64`-typed offset vectors of the same lane count for gather/scatter.
    pub trait VectorIndexedBy<
        USIZE: UnsignedIntegerVector<Lanes = Self::Lanes>,
        U32: UnsignedIntegerVector<Lanes = Self::Lanes>,
        U64: UnsignedIntegerVector<Lanes = Self::Lanes>,
        ISIZE: SignedIntegerVector<Lanes = Self::Lanes>,
        I32: SignedIntegerVector<Lanes = Self::Lanes>,
        I64: SignedIntegerVector<Lanes = Self::Lanes>,
    >:
        GenericVector
        + IndexableVector<USIZE>
        + IndexableVector<U32>
        + IndexableVector<U64>
        + IndexableVector<ISIZE>
        + IndexableVector<I32>
        + IndexableVector<I64>
    {
    }

    impl<
        USIZE: UnsignedIntegerVector<Lanes = Self::Lanes>,
        U32: UnsignedIntegerVector<Lanes = Self::Lanes>,
        U64: UnsignedIntegerVector<Lanes = Self::Lanes>,
        ISIZE: SignedIntegerVector<Lanes = Self::Lanes>,
        I32: SignedIntegerVector<Lanes = Self::Lanes>,
        I64: SignedIntegerVector<Lanes = Self::Lanes>,
        R,
    > VectorIndexedBy<USIZE, U32, U64, ISIZE, I32, I64> for R
    where
        R: GenericVector
            + IndexableVector<USIZE>
            + IndexableVector<U32>
            + IndexableVector<U64>
            + IndexableVector<ISIZE>
            + IndexableVector<I32>
            + IndexableVector<I64>,
    {
    }
}

use self::helpers::*;

thermite_macros::simd_grid! {
    /// Names every fixed-width SIMD register a backend offers.
    ///
    /// Where [`NativeSimd`] gives you only the host's "natural" register width,
    /// `Simd` enumerates the full grid: lane counts of 2, 4, 8, 16 and 32 for
    /// every element type (8- to 64-bit integers, `f32`, `f64`), plus the
    /// platform-pointer-sized `usizexN` group and 1-lane slots for the 32- and
    /// 64-bit elements. The slots themselves are generated by `simd_grid!` from
    /// one table. Register widths that exceed the host's native width are
    /// emulated (a `Simd::f64x16` on SSE2 is an `ArrayRegister` of eight
    /// 2-lane `f64x2` registers), but they expose the same interface, so
    /// generic code never has to special-case the "register too wide" path.
    ///
    /// `Simd` is fine to bind directly when you want a specific width by name;
    /// [`NativeSimd`], [`SizedSimd`], [`FloatSimd`], and the free type aliases
    /// (`f32x4<S>`, etc.) at the module level are alternative entry points that
    /// can be more convenient in different contexts.
    pub trait Simd: NativeSimd {}
}

thermite_macros::simd_grid! {
    /// Reduced registers to 3 lanes, for 3D math operations. They are backed by 4-lane registers internally
    /// using [`ReducedRegister`], so they have the same alignment and nearly identical performance
    /// characteristics as 4-lane registers, but only use 3 lanes for data.
    pub trait Simd3A: Simd {}
}

thermite_macros::simd_grid! {
    impl<S: Simd> Simd3A for S {}
}

thermite_macros::simd_grid! {
    /// True 3-lane SIMD registers, for 3D math operations. Unlike [`Simd3A`], these registers
    /// are **not** guaranteed to be four-element aligned. The underlying storage may be a true
    /// 3-lane register on backends that support it natively (such as SPIR-V with `vec3`), or
    /// any other 3-lane representation the backend chooses.
    ///
    /// On most CPU backends, this will typically be implemented identically to [`Simd3A`]
    /// (using a [`ReducedRegister`] backed by the 4-lane register), since hardware SIMD has
    /// no true 3-lane representation. On GPU/shader backends, this can be implemented using
    /// native 3-component vector types.
    ///
    /// This trait is **not** automatically implemented. Each backend must opt in and define
    /// its own 3-lane register types.
    pub trait Simd3: Simd3A {}
}

thermite_macros::simd_grid! {
    /// Names every SIMD register a backend offers, parameterized by a single
    /// type-level lane count `Width`.
    ///
    /// Where [`Simd`] gives you `f32x2`, `f32x4`, `f32x8`, `f32x16`, `f32x32` as separate
    /// associated types, `FixedWidthSimd<U4>` collapses them into a single
    /// `f32xN` associated type, and likewise for the other element types. This
    /// is what lets a function be written once and instantiated at the chosen
    /// width by callers.
    ///
    /// Implemented automatically for every backend at widths `U1`, `U2`, `U3`
    /// (via [`Simd3`]), `U4`, `U8`, `U16`, `U32`.
    ///
    /// # Example
    ///
    /// ```ignore
    /// fn process<S, W>(data: &mut [f32])
    /// where
    ///     S: FixedWidthSimd<W>,
    ///     W: Lanes,
    /// {
    ///     // `S::f32xN` is the f32 vector with `W` lanes on backend `S`.
    ///     let (_, chunks, _) = Vector::<S::f32xN>::align_slice_mut(data);
    ///     for c in chunks { *c = c.sqrt(); }
    /// }
    /// ```
    pub trait FixedWidthSimd<Width: Lanes>: Simd {}
}

thermite_macros::simd_grid! {
    impl<S: Simd> FixedWidthSimd<U1> for S {}
}

thermite_macros::simd_grid!(fixed_width);

thermite_macros::simd_grid! {
    impl<S: Simd3> FixedWidthSimd<U3> for S {}
}

thermite_macros::simd_grid! {
    /// SIMD types of the same element size but different lane counts, all based
    /// on the given fully formed element types.
    ///
    /// For example, `SizedSimd<f32, i32, u32>` provides all the fixed-size SIMD types
    /// with 32-bit elements, and `SizedSimd<f64, i64, u64>` provides all the fixed-size SIMD types
    /// with 64-bit elements.
    ///
    /// You can use this generically to write code that works with either 32-bit or 64-bit
    /// floating-point SIMD types and their associated integer types, like so:
    /// ```ignore
    /// fn my_func<S, T>(values: &[T]) -> T
    /// where
    ///     T: WellFormedFloatElement,
    ///     S: SizedSimd<T, <T as FloatElementWithBits>::SignedBits, <T as FloatElementWithBits>::Bits>,
    /// {
    ///     // do whatever you need with S::fxN, S::ixN, S::uxN, etc.
    ///     let (scalar_prefix, vectors, scalar_suffix) = Vector::<S::fxN>::from_slice(values);
    /// }
    /// ```
    pub trait SizedSimd<
        F: WellFormedFloatElement + FloatElementWithBits<SignedBits = I, Bits = U>,
        I: WellFormedSignedIntegerElement,
        U: WellFormedUnsignedIntegerElement,
    >: Simd {
        type NativeWidth: Lanes;

        // TODO: Figure out how to make these all WellFormed registers. There is currently some kind of mismatch
        // between the expected inner Element type and what is provided via the generic parameters. Specifying them
        // is weird/difficult.

        type fxN: FullyInteroperable<Self::ixN, Self::uxN, Lanes = Self::NativeWidth, Element = F, Unsigned = Self::uxN, Signed = Self::ixN>
            + FloatRegister<Bits = Self::uxN, SignedBits = Self::ixN> + IndexableRegister<Self::uxN>;
        type ixN: FullyInteroperable<Self::fxN, Self::uxN, Lanes = Self::NativeWidth, Element = I, Unsigned = Self::uxN, Signed = Self::ixN>
            + SignedIntegerRegister<Element = <F as FloatElementWithBits>::SignedBits> + IndexableRegister<Self::uxN>;
        type uxN: FullyInteroperable<Self::fxN, Self::ixN, Lanes = Self::NativeWidth, Element = U, Unsigned = Self::uxN, Signed = Self::ixN>
            + UnsignedIntegerRegister<Element = <F as FloatElementWithBits>::Bits> + IndexableRegister<Self::uxN>;
    }
}

/// Convenience over [`SizedSimd`]: pick a float element type, and the
/// matching signed/unsigned integer "bits" types are inferred automatically.
///
/// For `F = f32` this is exactly `SizedSimd<f32, i32, u32>`; for `F = f64`,
/// `SizedSimd<f64, i64, u64>`. Prefer this when the float type is the only
/// parameter your function cares about and you do not want to spell out
/// `<F as FloatElementWithBits>::SignedBits` etc.
///
/// # Example
///
/// ```ignore
/// fn sin_inplace<S, F>(data: &mut [F])
/// where
///     F: WellFormedFloatElement,
///     S: FloatSimd<F>,
///     Vector<S::fxN>: TranscendentalMath,
/// {
///     let (_, chunks, _) = Vector::<S::fxN>::align_slice_mut(data);
///     for c in chunks { *c = c.sin(); }
/// }
/// ```
pub trait FloatSimd<F: WellFormedFloatElement + FloatElementWithBits>:
    SizedSimd<F, <F as FloatElementWithBits>::SignedBits, <F as FloatElementWithBits>::Bits>
{
}

impl<S, F> FloatSimd<F> for S
where
    F: WellFormedFloatElement + FloatElementWithBits,
    S: SizedSimd<F, <F as FloatElementWithBits>::SignedBits, <F as FloatElementWithBits>::Bits>,
{
}

thermite_macros::simd_grid! {
    impl<S: Simd> SizedSimd<f32, i32, u32> for S {
        type NativeWidth = S::Native32Width;

        type fxN = S::f32xN;
        type ixN = S::i32xN;
        type uxN = S::u32xN;
    }
}

thermite_macros::simd_grid! {
    impl<S: Simd> SizedSimd<f64, i64, u64> for S {
        type NativeWidth = S::Native64Width;

        type fxN = S::f64xN;
        type ixN = S::i64xN;
        type uxN = S::u64xN;
    }
}

// =============================================================================
// Vector type aliases, parameterized by a backend `S`.
//
// These are the recommended way to spell a SIMD vector type in user code:
// pick a backend (`X86V3`, `Scalar`, or a generic `S: Simd`), and write
// `f32x4<S>` rather than `Vector<<S as Simd>::f32x4>`.
//
// The `xN` suffix follows the host's native width via `NativeSimd`; the
// numeric suffixes (`x2`/`x4`/`x8`/`x16`/`x32`) come from `Simd`. The `x3A` and
// `x3` variants come from `Simd3A`/`Simd3` (alpha-padded vs. true 3-lane).
// =============================================================================

/// `f32` vector at the backend's native 32-bit width.
pub type f32xN<S> = Vector<<S as NativeSimd>::f32xN>;
/// `i32` vector at the backend's native 32-bit width.
pub type i32xN<S> = Vector<<S as NativeSimd>::i32xN>;
/// `u32` vector at the backend's native 32-bit width.
pub type u32xN<S> = Vector<<S as NativeSimd>::u32xN>;

/// `f64` vector at the backend's native 64-bit width.
pub type f64xN<S> = Vector<<S as NativeSimd>::f64xN>;
/// `i64` vector at the backend's native 64-bit width.
pub type i64xN<S> = Vector<<S as NativeSimd>::i64xN>;
/// `u64` vector at the backend's native 64-bit width.
pub type u64xN<S> = Vector<<S as NativeSimd>::u64xN>;

/// 3-lane `f32` vector stored in a 4-lane register (alpha-padded). The
/// 4th lane carries no semantic value but keeps register alignment.
pub type f32x3A<S> = Vector<<S as Simd3A>::f32x3A>;
/// 3-lane `i32` vector in alpha-padded 4-lane storage. See [`f32x3A`].
pub type i32x3A<S> = Vector<<S as Simd3A>::i32x3A>;
/// 3-lane `u32` vector in alpha-padded 4-lane storage. See [`f32x3A`].
pub type u32x3A<S> = Vector<<S as Simd3A>::u32x3A>;

/// 3-lane `usize` vector in a true 3-lane representation (e.g. SPIR-V `vec3`).
pub type usizex3<S> = Vector<<S as Simd3>::usizex3>;
/// 3-lane `isize` vector in a true 3-lane representation. See [`usizex3`].
pub type isizex3<S> = Vector<<S as Simd3>::isizex3>;
/// 3-lane `f32` vector in a true 3-lane representation. See [`usizex3`].
pub type f32x3<S> = Vector<<S as Simd3>::f32x3>;
/// 3-lane `i32` vector in a true 3-lane representation. See [`usizex3`].
pub type i32x3<S> = Vector<<S as Simd3>::i32x3>;
/// 3-lane `u32` vector in a true 3-lane representation. See [`usizex3`].
pub type u32x3<S> = Vector<<S as Simd3>::u32x3>;

/// 3-lane `f64` vector in alpha-padded 4-lane storage. See [`f32x3A`].
pub type f64x3A<S> = Vector<<S as Simd3A>::f64x3A>;
/// 3-lane `i64` vector in alpha-padded 4-lane storage. See [`f32x3A`].
pub type i64x3A<S> = Vector<<S as Simd3A>::i64x3A>;
/// 3-lane `u64` vector in alpha-padded 4-lane storage. See [`f32x3A`].
pub type u64x3A<S> = Vector<<S as Simd3A>::u64x3A>;

/// 3-lane `f64` vector in a true 3-lane representation. See [`usizex3`].
pub type f64x3<S> = Vector<<S as Simd3>::f64x3>;
/// 3-lane `i64` vector in a true 3-lane representation. See [`usizex3`].
pub type i64x3<S> = Vector<<S as Simd3>::i64x3>;
/// 3-lane `u64` vector in a true 3-lane representation. See [`usizex3`].
pub type u64x3<S> = Vector<<S as Simd3>::u64x3>;

// 16-bit integer families (see `Simd`).

/// `i16` vector at the backend's widest native 16-bit width.
pub type i16xN<S> = Vector<<S as NativeSimd>::i16xN>;
/// `u16` vector at the backend's widest native 16-bit width.
pub type u16xN<S> = Vector<<S as NativeSimd>::u16xN>;

// 8-bit integer families (native width only, see `NativeSimd`).

/// `i8` vector at the backend's widest native 8-bit width (16 lanes on SSE, 32 on AVX2).
pub type i8xN<S> = Vector<<S as NativeSimd>::i8xN>;
/// `u8` vector at the backend's widest native 8-bit width (16 lanes on SSE, 32 on AVX2).
pub type u8xN<S> = Vector<<S as NativeSimd>::u8xN>;

thermite_macros::simd_grid!(aliases);

/// Generates a backend-local `aliases` submodule with every vector type
/// alias from [`crate::simd`] pre-bound to a specific backend.
///
/// Each backend invokes this once at its module root with its own
/// `<Backend>` type, producing `aliases::f32x4`, `aliases::f32xN`, etc.
/// without the `<S>` parameter, so user code that imports
/// `backend::x86_v3::prelude::*` (which re-exports `aliases::*`) gets the
/// short names by default.
macro_rules! decl_aliases {
    ($simd:ty) => {
        #[allow(non_camel_case_types)]
        pub mod aliases {
            use super::*;

            pub type f32xN = crate::simd::f32xN<$simd>;
            pub type i32xN = crate::simd::i32xN<$simd>;
            pub type u32xN = crate::simd::u32xN<$simd>;

            pub type f64xN = crate::simd::f64xN<$simd>;
            pub type i64xN = crate::simd::i64xN<$simd>;
            pub type u64xN = crate::simd::u64xN<$simd>;

            pub type f32x3A = crate::simd::f32x3A<$simd>;
            pub type i32x3A = crate::simd::i32x3A<$simd>;
            pub type u32x3A = crate::simd::u32x3A<$simd>;

            pub type usizex3 = crate::simd::usizex3<$simd>;
            pub type isizex3 = crate::simd::isizex3<$simd>;
            pub type f32x3 = crate::simd::f32x3<$simd>;
            pub type i32x3 = crate::simd::i32x3<$simd>;
            pub type u32x3 = crate::simd::u32x3<$simd>;

            pub type f64x3A = crate::simd::f64x3A<$simd>;
            pub type i64x3A = crate::simd::i64x3A<$simd>;
            pub type u64x3A = crate::simd::u64x3A<$simd>;

            pub type f64x3 = crate::simd::f64x3<$simd>;
            pub type i64x3 = crate::simd::i64x3<$simd>;
            pub type u64x3 = crate::simd::u64x3<$simd>;

            thermite_macros::simd_grid!(aliases for $simd);
        }
    };
}

use crate::vector::{
    BitCastVector, CastVector, ConcatVector, ExtendVector, FloatBlockVector, FloatBlockVectorWithBits, FloatVector,
    FloatVectorWithRegister, FullyInteroperable as FIV, GenericVector, IndexableVector, LinAlg3Vector, LinAlg4Vector,
    PackedFloatVector, Sad16Vector, Sad32Vector, Sad64Vector, SignedIntegerBlockVector, SignedIntegerVector,
    SignedIntegerVectorWithRegister, SwizzleVector, UnsignedIntegerBlockVector, UnsignedIntegerVector,
    UnsignedIntegerVectorWithRegister, WideningMulVector, DotAddVector,
};

thermite_macros::simd_grid! {
    /// Vector-level mirror of [`NativeSimd`]: names the native-width register
    /// types as [`Vector`] wrappers instead of raw registers.
    ///
    /// Auto-implemented for every [`NativeSimd`] backend, so user code can use
    /// `S::f32xN`, `S::i64xN`, etc. as fully-typed vector aliases. When you
    /// also need the underlying [`crate::register::Register`] type
    /// to be reachable, bound on [`NativeSimdVectorsWithRegisters`] instead.
    pub trait NativeSimdVectors: NativeIsa {}
}

thermite_macros::simd_grid! {
    /// Marker companion to [`NativeSimdVectors`] that also exposes each vector's
    /// underlying [`crate::register::Register`] type via
    /// [`VectorWithRegister`](crate::vector::VectorWithRegister).
    ///
    /// Bind on this when generic code needs to round-trip a vector to its raw
    /// register storage (rare, the usual reason is FFI or hand-tuned codegen).
    pub trait NativeSimdVectorsWithRegisters: NativeSimd + NativeSimdVectors {}
}

thermite_macros::simd_grid! {
    impl<S: NativeSimd> NativeSimdVectors for S {}
}

impl<S: NativeSimd> NativeSimdVectorsWithRegisters for S {}

thermite_macros::simd_grid! {
    /// Vector-level mirror of [`Simd`]: names every fixed-width register type
    /// the backend offers, as [`Vector`] wrappers.
    ///
    /// Auto-implemented for every [`Simd`] backend. Provides every fixed-width
    /// slot (lane counts 1 to 32), as the vector equivalents of the same names on
    /// [`Simd`]. When you also need each vector's underlying
    /// [`crate::register::Register`], bound on
    /// [`SimdVectorsWithRegisters`] instead.
    pub trait SimdVectors: NativeSimdVectors {}
}

thermite_macros::simd_grid! {
    /// Marker companion to [`SimdVectors`] that also exposes each vector's
    /// underlying [`crate::register::Register`] type.
    ///
    /// Bind on this when generic code needs to move a fixed-width vector to or
    /// from its raw register storage.
    pub trait SimdVectorsWithRegisters: Simd + NativeSimdVectorsWithRegisters {}
}

thermite_macros::simd_grid! {
    /// Vector-level mirror of [`Simd3A`]: names the alpha-padded 3-lane vector
    /// types (`f32x3A`, `i32x3A`, etc.) as [`Vector`] wrappers.
    ///
    /// Auto-implemented for every [`Simd3A`] backend. The 3-lane vectors share
    /// storage with the corresponding 4-lane registers. The 4th lane carries
    /// no semantic value but keeps alignment intact, which makes shuffles and
    /// other lane-aware ops cheap. For the truly-3-lane variant (e.g. SPIR-V
    /// `vec3`), use [`Simd3Vectors`].
    pub trait Simd3AVectors: SimdVectors {}
}

thermite_macros::simd_grid! {
    /// Marker companion to [`Simd3AVectors`] that also exposes each vector's
    /// underlying [`crate::register::Register`] type.
    pub trait Simd3AVectorsWithRegisters: SimdVectorsWithRegisters + Simd3A + Simd3AVectors {}
}

thermite_macros::simd_grid! {
    /// Vector-level mirror of [`Simd3`]: names the truly-3-lane vector types
    /// (`f32x3`, `i32x3`, etc.) as [`Vector`] wrappers.
    ///
    /// Only backends with a real 3-lane representation (GPU/shader targets such
    /// as SPIR-V with `vec3`) give these types distinct storage. On CPU backends
    /// this is normally identical to [`Simd3AVectors`], because the
    /// implementation re-uses the alpha-padded form. Use it when you care about the
    /// "no padding lane" semantics, e.g. when emitting GPU shader code.
    pub trait Simd3Vectors: Simd3AVectors {}
}

thermite_macros::simd_grid! {
    /// Marker companion to [`Simd3Vectors`] that also exposes each vector's
    /// underlying [`crate::register::Register`] type.
    pub trait Simd3VectorsWithRegisters: SimdVectorsWithRegisters + Simd3 + Simd3Vectors {}
}

thermite_macros::simd_grid! {
    impl<S: Simd> SimdVectors for S {}
}

impl<S: Simd> SimdVectorsWithRegisters for S {}

thermite_macros::simd_grid! {
    impl<S: Simd3A> Simd3AVectors for S {}
}

impl<S: Simd3A> Simd3AVectorsWithRegisters for S {}

thermite_macros::simd_grid! {
    impl<S: Simd3> Simd3Vectors for S {}
}

impl<S: Simd3> Simd3VectorsWithRegisters for S {}
