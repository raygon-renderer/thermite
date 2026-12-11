//! Linear-phase FIR design: the window method ([`firwin`], [`firwin2`], with [`kaiserord`]
//! for Kaiser-window lengths), weighted least squares ([`firls`]), and equiripple
//! (minimax) designs by the Parks-McClellan / Remez exchange ([`remez`], [`halfband`],
//! [`hilbert`]).
//!
//! Every design returns the taps of a linear-phase filter, `h[n] = h[N - 1 - n]`
//! ([`Symmetry::Even`]) or `h[n] = -h[N - 1 - n]` ([`Symmetry::Odd`]). Its frequency
//! response is `$H(e^{j\omega}) = e^{-j\omega (N-1)/2} A(\omega)$` for even symmetry and
//! `$j e^{-j\omega (N-1)/2} A(\omega)$` for odd symmetry, with `A` real: the `desired`
//! values of the design functions are values of `A` (the convention of McClellan, Parks
//! and Rabiner 1973 and of `scipy.signal`). An odd-symmetric design with `A = -1` is the
//! Hilbert transformer `$-j \operatorname{sgn} \omega$`.
//!
//! The four combinations of symmetry and length are the classic types: even symmetry
//! with odd length (type I, no forced zeros), even length (type II, `A(\pi) = 0`), odd
//! symmetry with odd length (type III, `A(0) = A(\pi) = 0`), even length (type IV,
//! `A(0) = 0`).
//!
//! The window and least-squares designs are per lane: lanes can hold different band
//! edges or gains, and the taps come back per lane, ready for
//! [`Fir`](crate::filter::Fir) or (lane by lane) [`LaneFir`](crate::filter::LaneFir). The
//! Remez exchange branches on the error curve, so it runs on scalars. Its taps feed
//! [`DirectFir`](crate::conv::DirectFir) or any per-lane filter by splatting. Frequencies
//! are in Hz, below half of `sample_rate`. Design in `f64`: long designs lose
//! precision in `f32` well before the taps would.

mod halfband;
mod ls;
mod remez;
mod windowed;

pub use halfband::{halfband, hilbert};
pub use ls::firls;
pub use remez::{Remez, RemezError, RemezOptions, remez, remez_with};
pub use windowed::{DesignWindow, bessel_i0, firwin, firwin2, kaiser, kaiser_atten, kaiser_beta, kaiserord};

/// The symmetry of a linear-phase FIR.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Symmetry {
    /// `h[n] = h[N - 1 - n]`: lowpass, highpass, bandpass, bandstop.
    Even,
    /// `h[n] = -h[N - 1 - n]`: differentiators and Hilbert transformers.
    Odd,
}
