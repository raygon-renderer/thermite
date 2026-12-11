//! Audio noise: [`Drift`], slow random wander for analog-style pitch and parameter drift.
//!
//! The general noise sources (white, pink, brown, Gaussian, MLS, sample and hold, value
//! and fractal noise) are in [`thermite_dsp::noise`].

mod drift;

pub use drift::Drift;
