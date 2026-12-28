//! Filters whose coefficients move to a new design one sample at a time.
//!
//! A block-rate design (one `tan` per block) followed by a per-sample ramp avoids the
//! zipper noise of stepping the coefficients once per block and the cost of designing
//! every sample. The ramps keep every intermediate filter stable: [`SvfRamp`] ramps the
//! SVF's design parameters and recomputes its coefficients each sample, and
//! [`BiquadRamp`] ramps the denominator coefficients, whose stability region (the
//! triangle `$|a_2| < 1,\ |a_1| < 1 + a_2$`) is convex.

use thermite::element::FloatElement;
use thermite::math::policy::Policy;
use thermite::prelude::*;

use super::biquad::{Biquad, BiquadCoefs};
use super::svf::{Svf, SvfCoefs};
use crate::node::Node;

/// `1 / frames` per lane.
#[inline(always)]
#[thermite::no_panic]
fn inv_frames<V: FloatVector>(frames: usize) -> V {
    V::ONE / V::splat(<V::Element as FloatElement>::from_int(frames as thermite::LargeInt))
}

/// An [`Svf`] whose design moves linearly to a target over a given number of samples
/// ([`set_target`](Self::set_target)): `g`, `k` and the output mix are interpolated and
/// the coefficients recomputed every sample of the ramp (one division), so every
/// intermediate filter is a valid SVF. Outside a ramp it costs what an [`Svf`] does.
#[derive(Debug, Clone, Copy)]
pub struct SvfRamp<V> {
    /// The filter, whose coefficients are overwritten during a ramp.
    pub svf: Svf<V>,
    from: SvfCoefs<V>,
    target: SvfCoefs<V>,
    t: V,
    dt: V,
    left: usize,
}

#[thermite::no_panic_all]
impl<V: FloatVector> SvfRamp<V> {
    /// A filter at rest with `coefs`.
    #[inline(always)]
    pub fn new(coefs: SvfCoefs<V>) -> Self {
        Self {
            svf: Svf::new(coefs),
            from: coefs,
            target: coefs,
            t: V::ZERO,
            dt: V::ZERO,
            left: 0,
        }
    }

    /// Moves from the current design to `target` over the next `frames` samples,
    /// reaching it exactly on the last one (`frames = 0` jumps).
    #[inline(always)]
    pub fn set_target(&mut self, target: SvfCoefs<V>, frames: usize) {
        if frames == 0 {
            self.svf.coefs = target;
        }
        self.from = self.svf.coefs;
        self.target = target;
        self.t = V::ZERO;
        self.dt = if frames == 0 { V::ZERO } else { inv_frames(frames) };
        self.left = frames;
    }

    /// The design being ramped to.
    #[inline(always)]
    pub fn target(&self) -> &SvfCoefs<V> {
        &self.target
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector + IntoVector<V>> Node<V> for SvfRamp<V> {
    const LATENCY: usize = 17;
    const FMA_OPS: usize = 12;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        if self.left > 0 {
            self.left -= 1;
            self.svf.coefs = if self.left == 0 {
                self.target
            } else {
                self.t += self.dt;
                self.from.lerp(&self.target, self.t)
            };
        }
        self.svf.tick_p::<P>(x)
    }

    /// Clears the filter state and finishes any ramp at its target.
    #[inline(always)]
    fn reset(&mut self) {
        self.svf.coefs = self.target;
        self.left = 0;
        self.svf.reset();
    }
}

/// A [`Biquad`] whose coefficients move linearly to a target over a given number of
/// samples ([`set_target`](Self::set_target)), one add per coefficient per sample. Both
/// ends stable means every intermediate section is stable.
#[derive(Debug, Clone, Copy)]
pub struct BiquadRamp<V> {
    /// The section, whose coefficients are overwritten during a ramp.
    pub biquad: Biquad<V>,
    target: BiquadCoefs<V>,
    delta: BiquadCoefs<V>,
    left: usize,
}

#[thermite::no_panic_all]
impl<V: FloatVector> BiquadRamp<V> {
    /// A section at rest with `coefs`.
    #[inline(always)]
    pub fn new(coefs: BiquadCoefs<V>) -> Self {
        Self {
            biquad: Biquad::new(coefs),
            target: coefs,
            delta: BiquadCoefs::arbitrary(V::ZERO, V::ZERO, V::ZERO, V::ZERO, V::ZERO),
            left: 0,
        }
    }

    /// Moves from the current coefficients to `target` over the next `frames` samples,
    /// reaching it exactly on the last one (`frames = 0` jumps).
    #[inline(always)]
    pub fn set_target(&mut self, target: BiquadCoefs<V>, frames: usize) {
        self.target = target;
        self.left = frames;
        if frames == 0 {
            self.biquad.coefs = target;
            return;
        }
        let r: V = inv_frames(frames);
        let c = &self.biquad.coefs;
        self.delta = BiquadCoefs::arbitrary(
            (target.a1 - c.a1) * r,
            (target.a2 - c.a2) * r,
            (target.b0 - c.b0) * r,
            (target.b1 - c.b1) * r,
            (target.b2 - c.b2) * r,
        );
    }

    /// The coefficients being ramped to.
    #[inline(always)]
    pub fn target(&self) -> &BiquadCoefs<V> {
        &self.target
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector + IntoVector<V>> Node<V> for BiquadRamp<V> {
    const LATENCY: usize = 4;
    const FMA_OPS: usize = 5;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        if self.left > 0 {
            self.left -= 1;
            let (c, d) = (&mut self.biquad.coefs, &self.delta);
            if self.left == 0 {
                *c = self.target;
            } else {
                c.a1 += d.a1;
                c.a2 += d.a2;
                c.b0 += d.b0;
                c.b1 += d.b1;
                c.b2 += d.b2;
            }
        }
        self.biquad.tick_p::<P>(x)
    }

    /// Clears the filter state and finishes any ramp at its target.
    #[inline(always)]
    fn reset(&mut self) {
        self.biquad.coefs = self.target;
        self.left = 0;
        self.biquad.reset();
    }
}
