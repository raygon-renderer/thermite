//! `HasIsa::Native`, the backend type reachable from any vector.
//!
//! Two properties are critical and neither is visible to a functional
//! test, so they are asserted directly here:
//!
//! 1. **`Native` names the backend that actually executes the vector.** A
//!    full-width slot reports its own backend, while an emulated `ArrayRegister`
//!    slot reports whatever its *lanes* run on, which is the owning backend
//!    for `ArrayRegister<F32x4V1, 2>` and `Scalar` for the Scalar backend's
//!    `ArrayRegister<i16, 2>`. A slot that silently
//!    forwarded the wrong one would hand callers a plausible-but-wrong
//!    register budget and alignment.
//! 2. **`ISA` and `Native::ISA` agree.** `HasIsa::ISA` (a supertrait of
//!    `CoreRegister`) defaults to `<Self::Native as HasIsa>::ISA`, so a type
//!    that overrides one but not the other would drift without any test
//!    noticing.

use thermite::backend::scalar::Scalar;
use thermite::prelude::*;
// The `f32x4<S>` / `f32xN<S>` aliases and `HasIsa` are not in the prelude.
use thermite::simd::*;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use thermite::backend::{x86_v1::X86V1, x86_v2::X86V2, x86_v3::X86V3};

/// Compile-time type equality: instantiating this is the assertion.
fn assert_native<V, S>()
where
    V: HasIsa<Native = S>,
    S: NativeIsa,
{
}

/// `V::ISA` and `V::Native::ISA` must be the same value.
fn assert_isa_agrees<V: HasIsa>() {
    assert_eq!(
        V::ISA,
        <V::Native as HasIsa>::ISA,
        "{:?} disagrees with its Native's ISA {:?}",
        V::ISA,
        <V::Native as HasIsa>::ISA
    );
}

#[test]
fn scalar_backend_names_itself() {
    assert_native::<Scalar, Scalar>();
    assert_native::<f32xN<Scalar>, Scalar>();
    assert_native::<f64x4<Scalar>, Scalar>();
    assert_native::<i16x2<Scalar>, Scalar>();

    assert_isa_agrees::<Scalar>();
    assert_isa_agrees::<f32xN<Scalar>>();
    assert_isa_agrees::<f64x4<Scalar>>();
}

/// Native-width and fixed-width slots carry their own backend, including the
/// `ArrayRegister`-emulated wide slots (`f32x16<X86V1>` is four `F32x4V1`s, so
/// it is still v1 code) and the `ReducedRegister`-backed narrow ones.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn x86_slots_name_their_own_backend() {
    assert_native::<X86V1, X86V1>();
    assert_native::<X86V2, X86V2>();
    assert_native::<X86V3, X86V3>();

    // Native width.
    assert_native::<f32xN<X86V1>, X86V1>();
    assert_native::<f32xN<X86V2>, X86V2>();
    assert_native::<f32xN<X86V3>, X86V3>();

    // Fixed width at, below, and above the native width.
    assert_native::<f32x4<X86V1>, X86V1>();
    assert_native::<f32x2<X86V1>, X86V1>();
    assert_native::<f32x16<X86V1>, X86V1>(); // ArrayRegister<F32x4V1, 4>
    assert_native::<f64x8<X86V2>, X86V2>();
    assert_native::<u8x16<X86V3>, X86V3>();
    assert_native::<f32x4<X86V3>, X86V3>(); // half-width on a 256-bit backend

    // Masks and the integer families ride along.
    assert_native::<u32x8<X86V3>, X86V3>();
    assert_native::<i64x2<X86V2>, X86V2>();

    // 1-lane slots carry the tier on the x86 backends.
    assert_native::<f32x1<X86V3>, X86V3>();
    assert_native::<f64x1<X86V3>, X86V3>();
    assert_native::<i32x1<X86V3>, X86V3>();
    assert_native::<u32x1<X86V3>, X86V3>();
    assert_native::<i64x1<X86V3>, X86V3>();
    assert_native::<u64x1<X86V3>, X86V3>();
    assert_native::<f32x1<X86V1>, X86V1>();
    assert_native::<f32x1<Scalar>, Scalar>();

    // A vector reaches its tier's 1-lane sibling through `Native` alone.
    same_type::<f32x1<<f32x8<X86V3> as HasIsa>::Native>, f32x1<X86V3>>();
    same_type::<f32x1<<Vector<f32> as HasIsa>::Native>, Vector<f32>>();
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn same_type<A: 'static, B: 'static>() {
    assert_eq!(core::any::TypeId::of::<A>(), core::any::TypeId::of::<B>());
}

/// The two-lane 8/16-bit slots are `ReducedRegister`s of each tier's 128-bit
/// register, so they report the tier, and only the Scalar backend's report `Scalar`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn two_lane_narrow_slots_report_their_tier() {
    assert_native::<i16x2<X86V3>, X86V3>();
    assert_native::<u16x2<X86V3>, X86V3>();
    assert_native::<i8x2<X86V3>, X86V3>();
    assert_native::<u8x2<X86V3>, X86V3>();

    assert_native::<i16x2<X86V2>, X86V2>();
    assert_native::<u8x2<X86V2>, X86V2>();
    assert_native::<i16x2<X86V1>, X86V1>();
    assert_native::<u8x2<X86V1>, X86V1>();
    assert_native::<i16x2<Scalar>, Scalar>();
    assert_native::<u8x2<Scalar>, Scalar>();

    assert_eq!(<i16x2<X86V3> as HasIsa>::ISA, thermite::isa::InstructionSet::X86V3);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn isa_agrees_with_native_isa() {
    assert_isa_agrees::<X86V1>();
    assert_isa_agrees::<X86V2>();
    assert_isa_agrees::<X86V3>();

    assert_isa_agrees::<f32xN<X86V1>>();
    assert_isa_agrees::<f32xN<X86V2>>();
    assert_isa_agrees::<f32xN<X86V3>>();
    assert_isa_agrees::<f32x16<X86V1>>();
    assert_isa_agrees::<f64x2<X86V2>>();
    assert_isa_agrees::<u8x16<X86V3>>();
    assert_isa_agrees::<i16x2<X86V3>>();
    assert_isa_agrees::<f32x1<X86V3>>();
    assert_isa_agrees::<u64x1<X86V3>>();
    assert_eq!(<f32x1<X86V3> as HasIsa>::ISA, thermite::isa::InstructionSet::X86V3);
}

/// Same properties for the AVX-512 backend (type-level only, nothing here
/// executes AVX-512 instructions, so it runs on any host).
#[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "avx512-tier1"))]
#[test]
fn x86_v4_slots_name_their_own_backend() {
    use thermite::backend::x86_v4::X86V4Default as X86V4;

    assert_native::<X86V4, X86V4>();
    assert_native::<f32xN<X86V4>, X86V4>();
    assert_native::<f32x4<X86V4>, X86V4>(); // quarter-width on a 512-bit backend
    assert_native::<f32x8<X86V4>, X86V4>();
    assert_native::<f64x16<X86V4>, X86V4>(); // ArrayRegister<F64x8V4, 2>
    assert_native::<u8x16<X86V4>, X86V4>();
    assert_native::<i16x2<X86V4>, X86V4>();
    assert_native::<f32x1<X86V4>, X86V4>();
    assert_native::<f64x1<X86V4>, X86V4>();

    assert_isa_agrees::<X86V4>();
    assert_isa_agrees::<f32x1<X86V4>>();
    assert_isa_agrees::<f32xN<X86V4>>();
    assert_isa_agrees::<f64x16<X86V4>>();
    assert_isa_agrees::<i16x2<X86V4>>();
    assert_eq!(<X86V4 as HasIsa>::ISA, thermite::isa::InstructionSet::X86V4);
}

/// The point of the whole thing: per-ISA properties reachable from a bound
/// that never mentions the backend.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn properties_reachable_from_a_vector_only_bound() {
    use generic_array::typenum::Unsigned;

    fn native_lanes<V: FloatVector>() -> usize {
        <<V::Native as NativeIsa>::Native32Width as Unsigned>::USIZE
    }

    fn registers<V: FloatVector>() -> usize {
        <<V::Native as NativeIsa>::Registers as Unsigned>::USIZE
    }

    assert_eq!(native_lanes::<f32xN<X86V3>>(), 8);
    assert_eq!(native_lanes::<f32xN<X86V1>>(), 4);
    assert_eq!(native_lanes::<f32xN<Scalar>>(), 1);

    assert_eq!(registers::<f32xN<X86V1>>(), 8);
    assert_eq!(registers::<f32xN<X86V3>>(), 16);
}

/// An emulated type reporting `Unknown { .. }` takes the featureless `Scalar`
/// dispatch arm instead of the `unreachable_unchecked` fallthrough.
#[test]
fn unknown_isa_dispatches_to_scalar_arm() {
    use thermite::isa::InstructionSet;

    struct Emulated;

    // SAFETY: `Unknown { .. }` is always dispatchable and enables no target features.
    unsafe impl HasIsa for Emulated {
        type Native = Scalar;

        const ISA: InstructionSet = InstructionSet::Unknown {
            registers: 16,
            simd: true,
            unaligned_cheap: true,
            unroll: 3,
            masked: false,
            ilp: true,
        };
    }

    #[thermite::dispatch(S)]
    fn unroll_of<S: HasIsa>() -> usize {
        S::ISA.unroll_factor()
    }

    assert_eq!(unroll_of::<Emulated>(), 3);
    assert_eq!(unroll_of::<Scalar>(), InstructionSet::Scalar.unroll_factor());
}

/// `#[dispatch(S, outline)]` on a fn and on an impl block dispatches like the default.
#[test]
fn outlined_dispatch_matches_inline() {
    #[thermite::dispatch(S, outline)]
    fn unroll_of<S: HasIsa>() -> usize {
        S::ISA.unroll_factor()
    }

    struct Probe;

    #[thermite::dispatch(S, outline)]
    impl Probe {
        fn unroll_of<S: HasIsa>() -> usize {
            S::ISA.unroll_factor()
        }
    }

    assert_eq!(unroll_of::<Scalar>(), Scalar::ISA.unroll_factor());
    assert_eq!(Probe::unroll_of::<Scalar>(), Scalar::ISA.unroll_factor());

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        assert_eq!(unroll_of::<X86V1>(), X86V1::ISA.unroll_factor());
        assert_eq!(Probe::unroll_of::<X86V3>(), X86V3::ISA.unroll_factor());
    }
}
