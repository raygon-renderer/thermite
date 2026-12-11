//! Ready-made analytic curves, each with hand-computed jets of any order.
//!
//! Every shape is parameterized over `[0, 1]` (`segments() == 1`) and stores its
//! parameters as scalars `E`, shared by every lane.

mod bezier;
mod constant;
mod ellipse;
mod helix;
mod line;
mod rational;

pub use bezier::*;
pub use constant::*;
pub use ellipse::*;
pub use helix::*;
pub use line::*;
pub use rational::*;
