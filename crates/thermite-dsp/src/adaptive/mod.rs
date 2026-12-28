//! Adaptive filters: a FIR whose taps follow a reference signal so that its output
//! tracks a desired signal (system identification, echo and noise cancellation,
//! equalization).
//!
//! Every filter here takes a reference input `x` and a desired signal `d`, outputs the
//! filter's estimate `y` of `d` and the error `e = d - y`, and adapts its taps to shrink
//! `e`.
//!
//! - [`Lms`]: LMS, normalized LMS, leaky and sign variants in the time domain, one
//!   independent filter per lane (lanes = channels). `O(M)` per sample.
//! - [`Rls`]: recursive least squares with exponential forgetting in the inverse QR
//!   form (Givens rotations of a square root of the inverse correlation matrix), one
//!   filter per lane. `O(M^2)` per sample, far faster convergence for coloured input.
//! - [`Fdaf`]: the partitioned-block frequency-domain adaptive filter (multidelay
//!   filter) on an [`FftBackend`](crate::conv::FftBackend), frequency bins in lanes.
//!   `O(log B)` per sample per partition, for long filters (echo paths).
//! - [`Lsl`]: the a-priori least-squares lattice with error feedback, exact
//!   exponentially weighted least squares at every order in `O(M)` per sample, one
//!   filter per lane.
//! - [`McFdaf`]: the multichannel FDAF (several references, one desired signal, e.g.
//!   stereo echo cancellation), with per-channel or full cross-channel
//!   ([`McNormalization`]) normalization.

mod fdaf;
mod gram_layout;
mod lattice;
mod lms;
mod mcfdaf;
mod rls;

pub use fdaf::{Constraint, Fdaf, Normalization};
pub use lattice::Lsl;
pub use mcfdaf::{McFdaf, McNormalization};
pub use lms::{Lms, LmsKind};
pub use rls::Rls;
