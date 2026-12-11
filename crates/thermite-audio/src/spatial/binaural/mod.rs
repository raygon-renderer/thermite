//! Binaural decoding of an ambisonic bus: per-channel ear filters designed from a set of
//! head-related impulse responses (HRIRs), run by [`MimoUpols`].
//!
//! A plane wave from direction `d` reaches the bus as `$s\,Y_n(d)$` (SN3D, ACN). With ear
//! filters `$H_n$` the decoder outputs `$s \sum_n Y_n(d) H_n$`, which should match the
//! measured head-related transfer function (HRTF) `h(d)`. Per frequency that is a least
//! squares fit over the measured directions `$d_k$`:
//!
//! ```math
//! \min_H \sum_k \Big| \sum_n Y_n(d_k) H_n - h(d_k) \Big|^2.
//! ```
//!
//! A 3rd-order bus cannot hold the fine phase (interaural delay) structure above about
//! 1.5-2 kHz, so there the fit drops phase and matches magnitudes only,
//! `$\big|\sum_n Y_n(d_k) H_n\big|$` to `$|h(d_k)|$`, taking each direction's phase from
//! the reconstruction itself (MagLS: C. Schoerkhuber, M. Zaunschirm, R. Hoeldrich, "Binaural
//! rendering of Ambisonic signals via magnitude least squares", DAGA 2018). An optional
//! diffuse-field covariance constraint restores each ear's diffuse energy and the
//! interaural coherence the fit loses, at some cost to front/back cues
//! ([`MagLs::covariance`]).
//!
//! Three departures from the published method, measured on MIT KEMAR and SADIE II (see
//! [`MagLs::new`]):
//! - Each frequency bin's magnitude fit starts from that bin's least squares solution
//!   instead of the previous bin's ([`MagLsStart`]), which removes a deep far-ear hole
//!   that made lateral sources about 3 dB too wide.
//! - The fit alternates 16 times per bin instead of once.
//! - One interaural level difference correction pass reweights the shadowed ear and
//!   redesigns ([`MagLs::ild_passes`]).
//!
//! - [`Hrirs`] / [`HrirSet`]: HRIRs from any source (borrowed or owned), resampled to
//!   the running rate with [`thermite_dsp::resample::Resampler`].
//! - [`magls`]: the filter design (init time, `f64`).
//! - [`set_filters`] / [`MidSideDecoder`]: run the designed filters, as a full filter
//!   matrix ([`MimoUpols`], inputs = channels, outputs = ears) or, for left-right
//!   symmetric filters, one filter per channel.
//!
//! [`MimoUpols`]: thermite_dsp::conv::MimoUpols

mod bilateral;
mod decoder;
mod hrirs;
mod imagls;
mod magls;

pub use bilateral::*;
pub use decoder::*;
pub use hrirs::*;
pub use imagls::{IMagLs, Solver};
pub use magls::*;
