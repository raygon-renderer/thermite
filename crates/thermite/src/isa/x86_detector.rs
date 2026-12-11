use super::InstructionSet;

/// Uncached detection. `InstructionSet::get` runs this once through a
/// [`DetectOnce`](super::DetectOnce) and publishes the answer.
pub fn detect() -> InstructionSet {
    // Hand-rolled `cpuid` (see `crate::isa::x86`) rather than a detection
    // crate: the same module already has to speak `cpuid` for cache and
    // topology queries, so this costs nothing and drops a dependency.
    // Its AVX-class flags already fold in the `XCR0` check:
    // the OS must save YMM/ZMM state, not just the CPU implement it.
    let features = crate::isa::x86::features();

    // Each rung is chosen only if the CPU supports every feature its
    // `#[dispatch]` trampolines are compiled with. `target_features!` reads that
    // list from the same table the trampolines use, so the two cannot drift. A
    // hypervisor masking one feature (F16C, BMI2, ...) drops to the next rung
    // instead of executing encodings the CPU lacks.
    //
    // X86V4 is also gated on AVX512F. Without an `avx512-tier*` feature there
    // is no v4 backend and the dispatch table runs x86-v3 code for the X86V4
    // rung, so its list is the v3 one, but `InstructionSet` consumers still see
    // the wider-register, masked-ops rung.
    use thermite_macros::target_features;

    if features.avx512f && features.supports(target_features!(X86V4)) {
        InstructionSet::X86V4
    } else if features.supports(target_features!(X86V3)) {
        InstructionSet::X86V3
    } else if features.supports(target_features!(X86V2)) {
        InstructionSet::X86V2
    } else if features.supports(target_features!(X86V1)) {
        InstructionSet::X86V1
    } else {
        InstructionSet::Scalar
    }
}
