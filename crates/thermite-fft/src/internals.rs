//! The crate's implementation modules. Public only with the unstable `internals` feature, for
//! this crate's own tests and benches: anything here may change without notice. The API is
//! what the crate root re-exports.

#[path = "algorithm/mod.rs"]
pub mod algorithm;
#[path = "buffers.rs"]
pub mod buffers;
#[path = "cache.rs"]
pub mod cache;
#[path = "common.rs"]
pub mod common;
#[cfg(any(feature = "dual", feature = "compensated"))]
#[path = "composite.rs"]
pub mod composite;
#[path = "interleaved.rs"]
pub mod interleaved;
#[path = "interleaved_c2.rs"]
pub mod interleaved_c2;
#[path = "multidim.rs"]
pub mod multidim;
#[path = "plan.rs"]
pub mod plan;
#[path = "policy.rs"]
pub mod policy;
#[path = "scalar_ref.rs"]
pub mod scalar_ref;
#[path = "small.rs"]
pub mod small;
#[path = "small_planar.rs"]
pub mod small_planar;
#[path = "small_real.rs"]
pub mod small_real;
#[path = "stage_bodies.rs"]
pub mod stage_bodies;
#[path = "tuning.rs"]
pub mod tuning;
#[path = "twiddles.rs"]
pub mod twiddles;
#[path = "vector_utils.rs"]
pub mod vector_utils;
