//! Modulation and spectral effects: chorus / flanger / vibrato ([`Chorus`]), phaser,
//! ring modulators, rotary speaker, channel vocoder and ping-pong delay. The Hilbert
//! transformer and frequency shifter are in [`thermite_dsp::hilbert`].
//!
//! Lanes are independent instances (voices, or the channels of a bus with per-lane
//! settings such as an LFO phase offset for stereo), except in the [`Vocoder`], whose
//! lanes are its bands.

use thermite::math::TranscendentalMathWithPolicy;
use thermite::math::policy::Policy;
use thermite::prelude::*;

mod chorus;
mod phaser;
mod pingpong;
mod ringmod;
mod rotary;
mod vocoder;

pub use chorus::{Chorus, FeedbackTap};
pub use phaser::Phaser;
pub use pingpong::PingPong;
pub use ringmod::{DiodeRing, diode_curve};
#[cfg(feature = "alloc")]
pub use rotary::OwnedRotary;
pub use rotary::{Rotary, RotorSpeed};
pub use vocoder::Vocoder;

/// Waveform of an effect's low-frequency oscillator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LfoShape {
    /// `sin(2 pi phase)`.
    Sine,
    /// Triangle in -1...1 with the sine's phase: 0 at phase 0, 1 at 1/4.
    Triangle,
}

/// Phase accumulator plus a bipolar shape, shared by the effects.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Lfo<V> {
    phase: V,
    step: V,
    phase0: V,
    shape: LfoShape,
}

#[thermite::no_panic_all]
impl<V: FloatVector> Lfo<V> {
    #[inline(always)]
    pub(crate) fn new(sample_rate: V, rate: V, phase: V, shape: LfoShape) -> Self {
        Self {
            phase,
            step: rate / sample_rate,
            phase0: phase,
            shape,
        }
    }

    #[inline(always)]
    pub(crate) fn set_rate(&mut self, sample_rate: V, rate: V) {
        self.step = rate / sample_rate;
    }

    /// The phase before this sample's step.
    #[inline(always)]
    pub(crate) fn advance(&mut self) -> V {
        let p = self.phase;
        let next = p + self.step;
        self.phase = next - next.floor();
        p
    }

    #[inline(always)]
    pub(crate) fn reset(&mut self) {
        self.phase = self.phase0;
    }
}

#[thermite::no_panic_all]
impl<V: TranscendentalMathWithPolicy> Lfo<V> {
    /// The shape at `phase` cycles (any value, it wraps).
    #[inline(always)]
    pub(crate) fn shape_at<P: Policy>(&self, phase: V) -> V {
        match self.shape {
            LfoShape::Sine => (phase + phase).sin_pi_p::<P>(),
            LfoShape::Triangle => {
                let q = phase + const_three_quarters::<V>();
                (q - q.floor() - V::HALF).abs().mul_adde(V::TWO + V::TWO, -V::ONE)
            }
        }
    }
}

#[inline(always)]
#[thermite::no_panic]
fn const_three_quarters<V: FloatVector>() -> V {
    thermite::const_splat!(ratio <V::Element>: 3 / 4)
}
