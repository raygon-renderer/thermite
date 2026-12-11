//! The algorithms. One file each, each holding its plan-time construction, its
//! generic execute, and its own unit tests.
//!
//! There is no per-ISA subdirectory here and there never will be. Each algorithm is
//! written once over `V: FloatVector`, and dispatch picks the backend.
//!
//! Everything here vectorizes **across** butterflies (lane `l` of a register is a
//! different butterfly at the same stage position), so one source compiles at every
//! lane count, from `LANES = 1` (the scalar backend, a legitimate target) up. No kernel
//! may assume a specific `LANES`. Lane width becomes visible only in
//! [`crate::vector_utils`].
//!
//! Rules that apply to every file in this module:
//!
//! * No closures, no `core::array::map`/`from_fn`. Hand-roll `while` loops.
//!   Under `target_feature` those combinators fail to inline and silently fall
//!   back to scalar code. `#[inline(always)]` helpers are fine.
//! * `mul_adde`, never `mul_add`. The always-fused form lowers to the emulated
//!   correctly rounded FMA without hardware FMA, which an FFT does not need. The
//!   `sqrt(log N) * eps` error bound does not depend on fused rounding.
//! * `permutev_const::<I>` (immediate shuffles), never runtime `permutev`
//!   (index-vector loads plus `pshufb`).
//! * No runtime dispatch. The ISA is chosen once, at [`crate::plan`]'s execute. Below it
//!   everything is generic over the block type, so recursion between algorithms (a Rader
//!   plan calling a Stockham plan) stays inside the caller's `target_feature` context.
//!   Kernels that loop over a whole buffer are `#[thermite::dispatch(C, outline)]`: one
//!   out-of-line copy per block type, with that type's features, and no ISA match.

pub mod batch_aos;
pub mod bluestein;
pub mod codelets;
pub mod rader;
pub mod real;
pub mod single;
pub mod sixstep;
pub mod stockham;
pub mod twopass;
