//! Input-driven control envelopes.

use thermite::math::policy::Policy;
use thermite::prelude::*;

use thermite_dsp::node::Node;

/// A control function of time (seconds) and the node's input, evaluated per lane at
/// segment boundaries by [`EnvelopeIn`]. Closures `FnMut(V, V) -> V` (time, input)
/// implement it.
pub trait ControlIn<V> {
    /// The control value at time `t` seconds, given the input `x`.
    fn value(&mut self, t: V, x: V) -> V;
}

impl<V, F: FnMut(V, V) -> V> ControlIn<V> for F {
    #[inline(always)]
    fn value(&mut self, t: V, x: V) -> V {
        self(t, x)
    }
}

/// Control-rate envelope of time and input: every `interval` samples it evaluates
/// `f(t_end, x)` at the end of the next segment, with `x` the input on the segment's
/// first sample, and ramps linearly to it. The first segment starts at `f(0, x)` of the
/// first input. Between boundaries the input is ignored, so it is sampled at the
/// control rate.
///
/// As [`Envelope`](crate::envelope::Envelope), segments are exactly `interval` samples,
/// so all lanes refresh together.
pub struct EnvelopeIn<V, C> {
    control: C,
    /// Segments started since time 0.
    segments: u64,
    interval: usize,
    /// Seconds per segment.
    span: V,
    inv_interval: V,
    countdown: usize,
    started: bool,
    value: V,
    slope: V,
    next: V,
}

impl<V: FloatVector, C: ControlIn<V>> EnvelopeIn<V, C> {
    /// `interval` samples per segment (at least 1).
    #[inline(always)]
    pub fn new(sample_rate: V, interval: usize, control: C) -> Self {
        let interval = interval.max(1);
        let samples = V::splat(<V::Element as FloatElement>::from_int(interval as thermite::LargeInt));
        Self {
            control,
            segments: 0,
            interval,
            span: V::ONE / sample_rate * samples,
            inv_interval: V::ONE / samples,
            countdown: 0,
            started: false,
            value: V::ZERO,
            slope: V::ZERO,
            next: V::ZERO,
        }
    }

    /// Restarts at time 0. The next input sets the first value again.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.segments = 0;
        self.countdown = 0;
        self.started = false;
    }
}

impl<V: FloatVector, C: ControlIn<V>> Node<V> for EnvelopeIn<V, C> {
    const LATENCY: usize = 3;
    const FMA_OPS: usize = 1;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        if self.countdown == 0 {
            self.value = if self.started {
                self.next
            } else {
                self.control.value(V::ZERO, x)
            };
            self.started = true;
            self.segments = self.segments.wrapping_add(1);
            self.next = self.control.value(super::segment_time(self.segments, self.span), x);
            self.slope = (self.next - self.value) * self.inv_interval;
            self.countdown = self.interval;
        }
        let out = self.value;
        self.value += self.slope;
        self.countdown -= 1;
        out
    }

    #[inline(always)]
    fn reset(&mut self) {
        EnvelopeIn::reset(self);
    }
}
