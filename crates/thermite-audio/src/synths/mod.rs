//! Complete instruments built from the crate's nodes, one voice per lane.
//!
//! - [`pluck`]: Karplus-Strong plucked strings (with Jaffe-Smith extended
//!   strings) and a strummed-chord renderer.

pub mod pluck;

pub use pluck::{KsString, Pluck, Strum, render_strum, strum_buffer_len};
