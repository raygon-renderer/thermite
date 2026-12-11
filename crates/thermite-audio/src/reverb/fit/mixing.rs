//! Mixing time: where an impulse response turns from separate early reflections into
//! diffuse, noise-like reverberation, and a statistical model (an FDN, filtered noise)
//! can take over from the measurement.
//!
//! Measured with Abel and Huang's normalized echo density
//! ([`analysis::echo_density`](crate::reverb::analysis::echo_density)): the fraction of samples
//! in a sliding window beyond the window's RMS, divided by that fraction for Gaussian
//! noise. Sparse reflections give values near 0, a diffuse tail about 1. Lindau,
//! Kosanke and Weinzierl ("Perceptual evaluation of model- and signal-based predictors
//! of the mixing time in binaural room impulse responses", JAES, 2012) found it among
//! the better signal-based predictors of the perceived mixing time.

use crate::reverb::analysis::echo_density;

use super::decay::onset;

/// Settings of [`mixing_time`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MixingOptions {
    /// Echo density window length in seconds.
    pub window: f64,
    /// Normalized echo density that counts as diffuse.
    pub threshold: f64,
    /// Longest stretch after the onset searched, in seconds.
    pub search: f64,
}

impl Default for MixingOptions {
    /// A 20 ms window, threshold 0.9, searched over the first second. In Gaussian noise
    /// the density scatters about 1 with a standard deviation of about 0.04 at this
    /// window (simulated), so a threshold of 1 is first met at a random point after the
    /// response is already diffuse. 0.9 is 2.5 deviations down.
    fn default() -> Self {
        Self {
            window: 0.02,
            threshold: 0.9,
            search: 1.0,
        }
    }
}

/// The first sample of `h` after its onset ([`onset`]) at which the normalized echo
/// density reaches `options.threshold`. `None` if `h` is silent or never gets there
/// within `options.search` seconds.
pub fn mixing_time(h: &[f64], sample_rate: f64, options: &MixingOptions) -> Option<usize> {
    let start = onset(h)?;
    let end = h.len().min(start + (options.search * sample_rate) as usize);
    let ned = echo_density(&h[start..end], sample_rate, options.window);
    ned.iter().position(|&d| d >= options.threshold).map(|n| start + n)
}
