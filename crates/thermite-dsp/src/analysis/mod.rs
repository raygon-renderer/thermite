//! Spectral analysis: DFT bins of a stream (Goertzel, sliding DFT), averaged spectra
//! (periodogram, Welch, cross spectra, coherence, spectrograms) and short-time Fourier
//! analysis and synthesis, the chirp-z transform, Slepian tapers and multitaper spectra,
//! correlation and time-delay estimation, spectra of unevenly sampled data, and
//! parametric line spectra (MUSIC, root-MUSIC, ESPRIT, Prony, the matrix pencil) with the
//! polynomial roots and eigenvalue solvers they need.
//!
//! The FFT-based estimators take any [`FftBackend`](crate::conv::FftBackend) of the
//! transform length they need, and work on one signal in the element type.

mod goertzel;
mod spectrum;

pub use goertzel::{Goertzel, SlidingDft};
pub use spectrum::{
    Average, Detrend, Scaling, Segments, check_cola, check_nola, coherence, coherence_p, csd, csd_p, istft, periodogram, spectrogram, stft,
    welch, welch_p,
};

mod czt;
pub use czt::*;

mod dpss;
pub use dpss::*;
mod multitaper;
pub use multitaper::*;

mod correlate;
pub use correlate::*;
mod lomb;
mod subspace;
pub use subspace::{eigh_top, music};
pub use lomb::*;

mod exponential;
mod exponential_complex;
mod linalg;
mod roots;
mod svd;
pub use svd::{Svd, svd, svd_complex};
pub use exponential::{Esprit, Exponential, Prony, esprit, exponential_amplitudes, matrix_pencil, prony, root_music};
pub use exponential_complex::{
    esprit_complex, exponential_amplitudes_complex, matrix_pencil_complex, prony_complex, root_music_complex,
};
pub use linalg::{NoConvergence, eigh_top_complex, eigvals, eigvals_complex, lstsq, lstsq_complex};
pub use roots::{poly_roots, poly_roots_complex};
