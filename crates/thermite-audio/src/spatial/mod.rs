//! Placing sources in space.
//!
//! - [`pan`]: equal-power stereo pan weights.
//! - [`ambisonics`]: ACN / SN3D (AmbiX) encoding, block mixing and linear decoding.
//! - [`binaural`]: headphone decoding of the ambisonic bus from measured HRIRs (MagLS
//!   design, run as a filter-matrix convolution). Needs `alloc`.
//! - [`crosstalk`]: crosstalk cancellers for binaural playback over two speakers
//!   (HRIR-measured ITF, or RACE). Needs `alloc`.
//! - [`direct`]: per-source binaural rendering (minimum-phase HRIRs plus per-ear onset
//!   delays, interpolated), exact ITD for the sources that need it. Needs `alloc`.
//! - [`distance`]: gain laws, reverb send, ISO 9613-1 air absorption, spread,
//!   directivity / band gains, propagation delay. The air table needs `alloc`.
//! - [`motion`]: per-voice motion smoothing between physics-rate position snapshots and
//!   the audio blocks (interpolate, extrapolate or hold, per voice), with teleports
//!   judged against the motion.
//! - [`near`]: near-field cues inside about a metre: rigid-sphere per-ear shelves for
//!   the direct path, and a bass-boost near path for bus voices. Needs `alloc`.
//! - [`propagation`]: propagation delay per voice (time of flight and Doppler) with a
//!   slew limit and teleport crossfades, and the pitch-only Doppler ratio.
//! - [`rotation`]: rotating the bus (head tracking): spherical-harmonic rotation
//!   matrices and a block rotator that ramps between them.

pub mod ambisonics;
#[cfg(feature = "alloc")]
pub mod binaural;
#[cfg(feature = "alloc")]
pub mod crosstalk;
#[cfg(feature = "alloc")]
pub mod direct;
#[cfg(feature = "alloc")]
pub mod distance;
pub mod motion;
#[cfg(feature = "alloc")]
pub mod near;
pub mod pan;
pub mod propagation;
pub mod rotation;
