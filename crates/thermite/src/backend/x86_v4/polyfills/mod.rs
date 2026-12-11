//! x86-v4 polyfills. Inherits the whole x86 chain (generic < v1 < v2 < v3).
//! Helpers only expressible at v4 land here with the `*x_v4` naming scheme.

pub use crate::backend::x86_v3::polyfills::*;

pub mod bits;
pub mod casts;
pub mod dot;
mod funnel;
pub mod gather;
mod gfni;
pub mod lane_split;
pub mod math;
pub mod rem;
pub mod widening;

pub use bits::*;
pub use casts::*;
pub use dot::*;
pub use funnel::*;
pub use gather::*;
pub use gfni::*;
pub use lane_split::*;
pub use math::*;
pub use rem::{RemOpsV4, rem_quot_v4};
pub use widening::*;
