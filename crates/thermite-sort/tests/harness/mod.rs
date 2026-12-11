//! Shared ISA gate for the backend-parametrised sort suites.
//!
//! The suites name concrete backend types (`x86_v3::i32x8`, `x86_v4::i32x16`),
//! so a row for a backend the host cannot execute would SIGILL rather than
//! fail. [`run`] skips it visibly instead.
//!
//! The x86-v4 rows only exist under an `avx512-tier*` feature and only execute
//! under Intel SDE on an AVX2 host:
//!
//! ```text
//! just pkg=thermite-sort features=std,avx512-tier1 sde-test 1 "--test sort_slice"
//! ```

#![allow(dead_code)]

use thermite::isa::InstructionSet;
use thermite::simd::HasIsa;

/// Can the host execute the backend behind `T` (a backend, register or vector
/// type)? Capability order is the enum's declaration order within an
/// architecture, so `<=` is the whole check.
pub fn available<T: HasIsa>() -> bool {
    T::ISA <= InstructionSet::get()
}

/// Run one backend row, or skip it (visibly) when the host lacks the ISA.
pub fn run<T: HasIsa>(test: impl FnOnce()) {
    if !available::<T>() {
        eprintln!(
            "skipped: {:?} is not available on this host (detected {:?})",
            T::ISA,
            InstructionSet::get()
        );
        return;
    }
    test();
}
