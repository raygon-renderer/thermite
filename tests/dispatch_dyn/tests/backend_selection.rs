//! Which backend does `dispatch_dyn!` actually select?
//!
//! Every other test in this crate checks that the _numbers_ come out right, which
//! the scalar fallback also satisfies. That leaves a silent failure mode: if
//! `InstructionSet::get()` reports a rung the macro's backend table does not have
//! an arm for, the generated `match` drops into its `_ =>` scalar fallback and the
//! whole library runs one lane wide. Correct, and roughly an order of magnitude
//! slower.
//!
//! That is not hypothetical -- it is what AVX-512 hardware did before the x86-v4
//! backend landed. The x86 detector reports `X86V4` whenever `avx512f` is present,
//! so the macro's backend table needs an `X86V4` arm either way:
//!
//! - **With an `avx512-tier*` feature**, that arm is the real v4 backend and a V4
//!   host must reach 16 f32 lanes.
//! - **Without one**, the v4 registers are not compiled at all, and the arm
//!   deliberately points at x86-v3 -- so a V4 host must land on the *widest
//!   backend the build contains* (8 lanes), never on scalar.
//!
//! Both directions are asserted below, gated on the feature. Run under emulated
//! AVX-512 with `just sde-test 2 "--test backend_selection"` (and tiers 3, 10.1,
//! 10.2). Add `--features avx512-tier2` to exercise the first case.

use thermite::dispatch_dyn;
use thermite::isa::InstructionSet;
#[allow(unused_imports)]
use thermite::prelude::*;
use thermite::simd::HasIsa;

/// The ISA the runtime detector reports, and the ISA + native f32 lane count of
/// the backend `dispatch_dyn!` actually instantiated.
fn detected_and_selected() -> (InstructionSet, InstructionSet, usize) {
    let detected = InstructionSet::get();

    let (selected, lanes) =
        dispatch_dyn!(for<S> || -> (InstructionSet, usize) { (<S as HasIsa>::ISA, <f32xN as GenericVector>::LANES) });

    (detected, selected, lanes)
}

/// The native f32 width every x86 rung is expected to reach. `X86V4` is 16 only
/// when a tier feature actually compiled the v4 registers. Otherwise dispatch maps
/// that rung onto x86-v3 and 8 is the correct answer.
fn expected_lanes(isa: InstructionSet) -> Option<usize> {
    match isa {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        InstructionSet::X86V1 | InstructionSet::X86V2 => Some(4),
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        InstructionSet::X86V3 => Some(8),
        #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "avx512-tier1"))]
        InstructionSet::X86V4 => Some(16),
        #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), not(feature = "avx512-tier1")))]
        InstructionSet::X86V4 => Some(8),
        #[cfg(target_arch = "aarch64")]
        InstructionSet::NEON => Some(4),
        _ => None,
    }
}

/// A SIMD-capable CPU must never land on the scalar fallback.
///
/// This is the regression guard for the AVX-512 cliff: on a Zen 4 / Ice Lake /
/// Sapphire Rapids host (or under SDE), `detected` is `X86V4`, and without an
/// `X86V4` arm in the macro's backend table `selected` comes back `Scalar`.
#[test]
fn simd_hardware_does_not_fall_back_to_scalar() {
    let (detected, selected, lanes) = detected_and_selected();

    println!("detected={detected:?} selected={selected:?} f32xN::LANES={lanes}");

    if detected == InstructionSet::Scalar {
        return; // genuinely no SIMD here; the fallback is the right answer
    }

    assert_ne!(
        selected,
        InstructionSet::Scalar,
        "runtime detected {detected:?} but dispatch_dyn! fell through to the scalar \
         fallback -- the macro's backend table in thermite-macros/src/dispatch.rs has \
         no arm for {detected:?}"
    );
}

/// The selected backend must reach the full native width of the detected hardware.
///
/// Catches the softer version of the same bug: a V4 host correctly avoiding scalar
/// but landing on, say, x86-v3 and running 8 lanes where 16 are available.
#[test]
fn selected_backend_reaches_the_expected_width() {
    let (detected, selected, lanes) = detected_and_selected();

    let Some(expected) = expected_lanes(detected) else {
        return; // scalar or an arch without a fixed expectation
    };

    assert_eq!(
        lanes, expected,
        "runtime detected {detected:?} (expects {expected} f32 lanes) but dispatch_dyn! \
         selected {selected:?} at {lanes} lanes"
    );
}
