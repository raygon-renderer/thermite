//! A beat clock: a phase-locked oscillator steered by noisy beat-phase measurements.

use core::cmp::Ordering;

use thermite::LargeInt;
use thermite::prelude::*;

use super::{half, int};

/// A beat clock in frame time: phase `$\theta$` in cycles (`0..1`, a beat at each
/// wrap) advancing by its tempo `$\nu$` (cycles per frame) every frame, steered toward
/// each frame's measured beat phase `$\psi$` by a second-order phase-locked loop,
///
/// ```math
/// e = \langle \psi - \theta \rangle, \qquad
/// \theta \leftarrow \theta + w\, k_p\, e, \qquad
/// \nu \leftarrow \nu + w\, k_i\, e + a\,(f - \nu),
/// ```
///
/// with `$\langle\cdot\rangle$` wrapping to `$(-\tfrac12, \tfrac12]$`, a per-measurement
/// weight `$w \in [0, 1]$`, critically damped gains `$k_p = 2\zeta/\tau$`, `$k_i =
/// 1/\tau^2$` (`$\zeta = 1/\sqrt2$`, `$\tau$` frames), and a slow pull `$a = 1/(4\tau)$`
/// toward the tracker's tempo estimate `$f$`. The integral term makes the clock's own
/// tempo the phase-consistent one, so a small error in `$f$` does not turn into a
/// standing phase lag, and `$\nu$` stays within 3% of `$f$`.
///
/// The clock averages the measurement noise over about `$\tau / w$` frames and keeps
/// time through passages with no beat at all, which a generator synced to the music
/// wants. It relocks at once after a tempo change or a sustained phase error (a
/// half-beat slip).
#[derive(Clone, Copy, Debug)]
pub struct BeatClock<E> {
    phase: E,
    freq: E,
    kp: E,
    ki: E,
    anchor: E,
    locked: bool,
    /// Consecutive frames with a phase error over a quarter beat.
    slipping: usize,
    relock: usize,
}

impl<E: FloatElement> BeatClock<E> {
    /// A clock with loop time constant `tau > 0` frames (at full weight) that relocks after
    /// `relock` frames of more than a quarter beat of phase error.
    #[must_use]
    pub fn new(tau: E, relock: usize) -> Self {
        let inv = E::ONE / tau;
        Self {
            phase: E::ZERO,
            freq: E::ZERO,
            // 2 zeta = sqrt 2.
            kp: E::SQRT_2 * inv,
            ki: inv * inv,
            anchor: inv * half::<E>() * half::<E>(),
            locked: false,
            slipping: 0,
            relock,
        }
    }

    /// Whether the clock has a tempo and phase.
    #[inline(always)]
    pub fn locked(&self) -> bool {
        self.locked
    }

    /// Phase at the current frame, in cycles (`0..1`, 0 is a beat).
    #[inline(always)]
    pub fn phase(&self) -> E {
        self.phase
    }

    /// Tempo, in cycles per frame.
    #[inline(always)]
    pub fn freq(&self) -> E {
        self.freq
    }

    /// Forgets the lock, phase and tempo.
    pub fn reset(&mut self) {
        self.phase = E::ZERO;
        self.freq = E::ZERO;
        self.locked = false;
        self.slipping = 0;
    }

    /// Jumps to phase `psi` and tempo `f`.
    pub fn resync(&mut self, f: E, psi: E) {
        self.freq = f;
        self.phase = wrap_unit(psi);
        self.locked = true;
        self.slipping = 0;
    }

    /// Advances one frame at tempo `f`, then pulls toward the measured phase `psi` with
    /// weight `w` (no measurement: `w = 0`). Returns the beat crossing between the frame
    /// positions `ahead - 1/2` and `ahead + 1/2` from the new frame, if any, as its
    /// position from the new frame in frames.
    pub fn step(&mut self, f: E, psi: E, w: E, ahead: E) -> Option<E> {
        if !self.locked {
            if w > E::ZERO {
                self.resync(f, psi);
            }
            return self.crossing(ahead);
        }
        self.phase = wrap_unit(self.phase + self.freq);
        let e = wrap_half(psi - self.phase);
        let quarter = half::<E>() * half::<E>();
        if w > E::ZERO && (e > quarter || e < -quarter) {
            self.slipping += 1;
            if self.slipping >= self.relock {
                self.resync(f, psi);
                return self.crossing(ahead);
            }
        } else {
            self.slipping = 0;
        }
        // The tempo `f` comes from the same measurement as `psi`, so its anchor and the
        // band around it apply in proportion to `w` too: a frame that is not trusted
        // for phase does not steer the tempo either.
        self.phase = wrap_unit((self.kp * w).mul_adde(e, self.phase));
        let nu = (self.ki * w).mul_adde(e, self.freq);
        let nu = (self.anchor * w).mul_adde(f - nu, nu);
        let band = f * const { E::ConstRatio::<3, 100>::VALUE };
        let bounded = if nu > f + band {
            f + band
        } else if nu < f - band {
            f - band
        } else {
            nu
        };
        self.freq = w.mul_adde(bounded - nu, nu);
        self.crossing(ahead)
    }

    /// The beat between `ahead - 1/2` and `ahead + 1/2` frames from now, as its offset
    /// from now in frames.
    fn crossing(&self, ahead: E) -> Option<E> {
        if self.freq.partial_cmp(&E::ZERO) != Some(Ordering::Greater) {
            return None;
        }
        let a = self.phase + self.freq * (ahead - half::<E>());
        let b = a + self.freq;
        let k = whole_part(b);
        // `whole_part` is 0 for a negative `a` too, whose crossing at 0 is a beat.
        if !(a < E::ZERO) && whole_part(a) == k {
            return None;
        }
        Some(ahead + half::<E>() - (b - int(k as LargeInt)) / self.freq)
    }
}

/// `x` wrapped to `0..1` (0 if it is not finite).
#[inline(always)]
fn wrap_unit<E: FloatElement>(x: E) -> E {
    let y = x - <E as FloatElement>::floor(x);
    // Not below 1 for NaN, or a tiny negative `x` that rounds up.
    if y < E::ONE { y } else { E::ZERO }
}

/// `x` wrapped to `(-1/2, 1/2]`.
#[inline(always)]
fn wrap_half<E: FloatElement>(x: E) -> E {
    let y = wrap_unit(x);
    if y > half::<E>() { y - E::ONE } else { y }
}

/// `x`'s whole part, for small nonnegative `x` (generic elements have no float-to-int
/// conversion: binary steps down from 2^16).
#[inline(always)]
pub(super) fn whole_part<E: FloatElement>(x: E) -> usize {
    let mut i = 0usize;
    let mut step = 1usize << 16;
    while step > 0 {
        if int::<E>((i + step) as LargeInt) <= x {
            i += step;
        }
        step /= 2;
    }
    i
}
