//! First-order IIR sections: one-pole lowpass / highpass, DC blocker, allpass.

use thermite::generic_array::GenericArray;
use thermite::element::FloatElement;
use thermite::generic_array::typenum::{U1, U2};
use thermite::math::TranscendentalMath;
use thermite::math::policy::Policy;
use thermite::prelude::*;

use crate::linear::{LinearSystem, StateSpace};
use crate::math::flush;
use crate::node::{Node, Settle};

/// Coefficients of a [`FirstOrder`] section, `$y_n = b_0 x_n + b_1 x_{n-1} + p\,y_{n-1}$`:
///
/// ```math
/// H(z) = \frac{b_0 + b_1 z^{-1}}{1 - p z^{-1}}.
/// ```
///
/// One section covers the first-order lowpole, highpole, DC blocker and allpole, each a
/// design below. Storage `S` is a scalar (one design for every lane) or a vector (one per
/// lane). See the [module docs](crate::filter#coefficient-storage).
#[derive(Debug, Clone, Copy, thermite::Promote)]
pub struct FirstOrderCoefs<S> {
    /// Gain of the current input.
    pub b0: S,
    /// Gain of the previous input.
    pub b1: S,
    /// Pole: feedback gain of the previous output.
    pub p: S,
}

coefs_storage!(FirstOrderCoefs { b0, b1, p });

#[thermite::no_panic_all]
impl<S> FirstOrderCoefs<S> {
    /// Arbitrary coefficients.
    #[inline(always)]
    pub fn new(b0: S, b1: S, p: S) -> Self {
        Self { b0, b1, p }
    }
}

#[thermite::no_panic_all]
impl<F: FloatElement> FirstOrderCoefs<F> {
    /// Passes the input through unchanged ([`bypass_v`](Self::bypass_v) for vector storage).
    #[inline(always)]
    pub fn bypass() -> Self {
        Self::new(F::ONE, F::ZERO, F::ZERO)
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> FirstOrderCoefs<V> {
    /// As [`bypass`](FirstOrderCoefs::bypass), in vector storage.
    #[inline(always)]
    pub fn bypass_v() -> Self {
        Self::new(V::ONE, V::ZERO, V::ZERO)
    }

    #[inline(always)]
    fn build_lowpole_coeff(c: V) -> Self {
        Self::new(V::ONE - c, V::ZERO, c)
    }

    #[inline(always)]
    fn build_highpole_coeff(c: V) -> Self {
        Self::new(c, -c, c)
    }

    #[inline(always)]
    fn build_dcblock_coeff(c: V) -> Self {
        Self::new(V::ONE, -V::ONE, c)
    }

    #[inline(always)]
    fn build_allpole(delay: V) -> Self {
        let eta = (V::ONE - delay) / (V::ONE + delay);
        Self::new(eta, V::ONE, -eta)
    }
}

designs! {
    FirstOrderCoefs: FloatVector;
    /// One-pole lowpass from its feedback coefficient `c`, unit DC gain:
    /// `$y_n = (1 - c) x_n + c\,y_{n-1}$`.
    lowpole_coeff / lowpole_coeff_v => build_lowpole_coeff(c: A) -> coefs;
    /// One-pole, one-zero highpass from its coefficient `c`:
    /// `$y_n = c (y_{n-1} + x_n - x_{n-1})$`. Zero at DC, gain `$2c / (1 + c)$` at
    /// Nyquist. `c = 1` passes the input through.
    highpole_coeff / highpole_coeff_v => build_highpole_coeff(c: A) -> coefs;
    /// DC blocker from its coefficient `c`: `$y_n = x_n - x_{n-1} + c\,y_{n-1}$`.
    dcblock_coeff / dcblock_coeff_v => build_dcblock_coeff(c: A) -> coefs;
    /// First-order allpass with `delay` samples of group delay at DC (`delay > 0`):
    /// `$\eta = (1 - d) / (1 + d)$`, `$y_n = \eta (x_n - y_{n-1}) + x_{n-1}$`.
    allpole / allpole_v => build_allpole(delay: A) -> coefs;
}

#[thermite::no_panic_all]
impl<V: TranscendentalMath> FirstOrderCoefs<V> {
    #[inline(always)]
    fn build_lowpole(sample_rate: V, cutoff: V) -> Self {
        Self::build_lowpole_coeff((-V::TAU * cutoff / sample_rate).exp())
    }

    #[inline(always)]
    fn build_highpole(sample_rate: V, cutoff: V) -> Self {
        Self::build_highpole_coeff((-V::TAU * cutoff / sample_rate).exp())
    }

    #[inline(always)]
    fn build_dcblock(sample_rate: V, cutoff: V) -> Self {
        Self::build_dcblock_coeff(V::ONE - V::TAU * cutoff / sample_rate)
    }

    #[inline(always)]
    fn build_ou(sample_rate: V, tau: V) -> Self {
        let r = -(V::ONE / (tau * sample_rate));
        Self::new((-(r + r).exp_m1()).sqrt(), V::ZERO, r.exp())
    }
}

designs! {
    FirstOrderCoefs: TranscendentalMath;
    /// One-pole lowpass at `cutoff` Hz: `$c = e^{-2\pi f_c / f_s}$`.
    lowpole / lowpole_v => build_lowpole(sample_rate: A, cutoff: B) -> coefs;
    /// One-pole, one-zero highpass at `cutoff` Hz: `$c = e^{-2\pi f_c / f_s}$`.
    highpole / highpole_v => build_highpole(sample_rate: A, cutoff: B) -> coefs;
    /// DC blocker at `cutoff` Hz: `$c = 1 - 2\pi f_c / f_s$`.
    dcblock / dcblock_v => build_dcblock(sample_rate: A, cutoff: B) -> coefs;
    /// Ornstein-Uhlenbeck process with time constant `tau` seconds:
    /// `$y_n = a\,y_{n-1} + \sqrt{1 - a^2}\,x_n$`, `$a =
    /// e^{-1 / (\tau f_s)}$`, so unit-variance white input gives unit stationary
    /// variance. `1 - a^2` comes from `exp_m1` to avoid cancellation for long `tau`.
    ou / ou_v => build_ou(sample_rate: A, tau: B) -> coefs;
}

/// A first-order IIR section, see [`FirstOrderCoefs`]. Runs in `V` with coefficients
/// stored as `S` (scalar or per lane).
#[derive(Debug, Clone, Copy)]
pub struct FirstOrder<V, S = V> {
    /// Coefficients, replaceable between samples.
    pub coefs: FirstOrderCoefs<S>,
    x1: V,
    y1: V,
}

#[thermite::no_panic_all]
impl<V: FloatVector, S> FirstOrder<V, S> {
    /// A section at rest.
    #[inline(always)]
    pub fn new(coefs: FirstOrderCoefs<S>) -> Self {
        Self {
            coefs,
            x1: V::ZERO,
            y1: V::ZERO,
        }
    }

    /// Clears the state, keeping the coefficients.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.x1 = V::ZERO;
        self.y1 = V::ZERO;
    }
}

// Sections at rest from the frequency designs of `FirstOrderCoefs`, parameters as there.
filter_designs! {
    FirstOrder, FirstOrderCoefs: TranscendentalMath;
    lowpole / lowpole_v (sample_rate: A, cutoff: B);
    highpole / highpole_v (sample_rate: A, cutoff: B);
    dcblock / dcblock_v (sample_rate: A, cutoff: B);
    ou / ou_v (sample_rate: A, tau: B);
}

/// State `(x1, y1)` (order 2, not minimal, so a handoff continues this filter exactly):
///
/// ```math
/// A - I = \begin{pmatrix} -1 & 0 \\ b_1 & p - 1 \end{pmatrix}, \quad
/// B = \begin{pmatrix} 1 \\ b_0 \end{pmatrix}, \quad
/// C = \begin{pmatrix} b_1 & p \end{pmatrix}, \quad D = b_0.
/// ```
#[thermite::no_panic_all]
impl<V: FloatVector, S: IntoVector<V>> LinearSystem<V> for FirstOrder<V, S> {
    type Order = U2;
    type Outputs = U1;

    #[inline(always)]
    fn system(&self, lane: usize) -> StateSpace<V::Element, U2> {
        let c: FirstOrderCoefs<V> = self.coefs.into_vector();
        let [b0, b1, p] = [c.b0.extractv(lane), c.b1.extractv(lane), c.p.extractv(lane)];
        let one = V::Element::ONE;
        let mut s = StateSpace::default();
        s.a_delta[0][0] = -one;
        // Exact (Sterbenz) for poles in [1/2, 2], the slow ones where it matters.
        s.a_delta[1] = [b1, p - one].into();
        s.b[0][0] = one;
        s.b[1][0] = b0;
        s.c[0] = [b1, p].into();
        s.d[0][0] = b0;
        s
    }

    #[inline(always)]
    fn state(&self, lane: usize) -> GenericArray<V::Element, U2> {
        [self.x1.extractv(lane), self.y1.extractv(lane)].into()
    }

    #[inline(always)]
    fn set_state(&mut self, lane: usize, x: GenericArray<V::Element, U2>) {
        self.x1 = self.x1.insertv(lane, x[0]);
        self.y1 = self.y1.insertv(lane, x[1]);
    }
}

/// `$y = (b_0 + b_1) x / (1 - p)$`, the DC gain times the input.
#[thermite::no_panic_all]
impl<V: FloatVector, S: IntoVector<V>> Settle<V> for FirstOrder<V, S> {
    #[inline(always)]
    fn settle(&mut self, x: V) -> V {
        let c: FirstOrderCoefs<V> = self.coefs.into_vector();
        let y = (c.b0 + c.b1) * x / (V::ONE - c.p);
        self.x1 = x;
        self.y1 = y;
        y
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector, S: IntoVector<V>> Node<V> for FirstOrder<V, S> {
    // y1 -> y is one FMA.
    const LATENCY: usize = 4;
    const FMA_OPS: usize = 3;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        let c: FirstOrderCoefs<V> = self.coefs.into_vector();
        let y = flush::<V, P>(c.p.mul_adde(self.y1, c.b0.mul_adde(x, c.b1 * self.x1)));
        self.x1 = x;
        self.y1 = y;
        y
    }

    #[inline(always)]
    fn reset(&mut self) {
        FirstOrder::reset(self);
    }
}
