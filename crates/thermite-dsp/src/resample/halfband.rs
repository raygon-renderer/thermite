//! Polyphase IIR halfband filters: two parallel chains of allpass sections, for 2x up-
//! and downsampling with a few samples of delay.
//!
//! The lowpass is (Valenzuela and Constantinides, "Digital signal processing schemes for
//! efficient interpolation and decimation", IEE Proc. G 130(6), 1983; Regalia, Mitra and
//! Vaidyanathan, "The digital all-pass filter: a versatile signal processing building
//! block", Proc. IEEE 76(1), 1988, eqs. 6.2-6.4)
//!
//! ```math
//! G(z) = \tfrac12 \left[A_0(z^2) + z^{-1} A_1(z^2)\right], \qquad
//! A_b(z^2) = \prod_{i \equiv b \ (2)} \frac{a_i + z^{-2}}{1 + a_i z^{-2}},
//! ```
//!
//! the coefficients `a_0 < a_1 < ...` alternating between the two branches. At the low
//! rate each section is first order, `$y_n = a (x_n - y_{n-1}) + x_{n-1}$`, so `N`
//! coefficients cost `N` multiplies per low-rate sample in each direction. The
//! complementary highpass is `$\tfrac12 [A_0(z^2) - z^{-1} A_1(z^2)]$` and
//! `$|G|^2 + |H|^2 = 1$`: the passband ripple is fixed by the stopband attenuation
//! (`$10 \log_{10}(1 + 1 / (10^{A/10} - 1))$` dB, under `1e-5` dB for 60 dB).
//!
//! The coefficients come from the elliptic design in closed form (the nome series of
//! Lutovac and Milic, "Design of computationally efficient elliptic IIR filters with a
//! reduced number of shift-and-add operations in multipliers", EUSIPCO 1998, as
//! implemented in Laurent de Soras' HIIR): [`halfband_coefs`] for a coefficient count and
//! transition width, [`halfband_len`] for the count an attenuation needs,
//! [`halfband_attenuation`] for what a count achieves. The transition width is a
//! fraction of the high sample rate: the passband ends at `0.25 - w / 2`, the stopband
//! starts at `0.25 + w / 2`.

use num_traits::ToPrimitive;
use thermite::math::ScalarMath;
use thermite::math::policy::Policy;
use thermite::prelude::*;

use crate::math::flush_n;
use crate::node::Node;

/// Selectivity `k` and nome `q` of the elliptic halfband with transition width `w`.
#[inline(always)]
#[thermite::no_panic]
fn selectivity<E: FloatElement + ScalarMath>(w: E) -> (E, E) {
    let one = E::ONE;
    let k = ((one - (w + w)) * E::PI / E::from_int(4)).scalar_tan();
    let k = k * k;
    let kk = (one - k * k).scalar_sqrt().scalar_sqrt();
    let e = (one - kk) / (one + kk) / E::from_int(2);
    let e4 = (e * e) * (e * e);
    let q = e * (one + e4 * (E::from_int(2) + e4 * (E::from_int(15) + E::from_int(150) * e4)));
    (k, q)
}

/// `q^n` for a small integer `n`.
#[inline(always)]
#[thermite::no_panic]
fn powi<E: FloatElement>(q: E, n: usize) -> E {
    let mut p = E::ONE;
    for _ in 0..n {
        p = p * q;
    }
    p
}

/// Number of allpass coefficients for `attenuation` dB of stopband rejection with
/// transition width `w` (`0 < w < 0.5`). The filter order is `2 N + 1`.
pub fn halfband_len<E: FloatElement + ScalarMath + ToPrimitive>(attenuation: E, w: E) -> usize {
    let (_, q) = selectivity(w);
    let p = (-attenuation / E::from_int(10) * E::LN_10).scalar_exp();
    let a = p / (E::ONE - p);
    let t = (a * a / E::from_int(16)).scalar_ln() / q.scalar_ln();
    let whole = t.to_usize().expect("finite order");
    let order = if E::from_int(whole as thermite::LargeInt) < t { whole + 1 } else { whole };
    let order = if order % 2 == 0 { order + 1 } else { order }.max(3);
    (order - 1) / 2
}

/// Stopband attenuation in dB of the `n`-coefficient design with transition width `w`.
#[thermite::no_panic]
pub fn halfband_attenuation<E: FloatElement + ScalarMath>(n: usize, w: E) -> E {
    let (_, q) = selectivity(w);
    let order = 2 * n + 1;
    let a = E::from_int(4) * (q.scalar_ln() * E::from_int(order as i64) / E::from_int(2)).scalar_exp();
    -E::from_int(10) * (a / (E::ONE + a)).scalar_ln() / E::LN_10
}

/// The `N` allpass coefficients of the elliptic halfband with transition width `w`
/// (`0 < w < 0.5`, a negative or NaN one gives NaN), ascending.
#[thermite::no_panic]
pub fn halfband_coefs<E: FloatElement + ScalarMath, const N: usize>(w: E) -> [E; N] {
    let (k, q) = selectivity(w);
    let order = 2 * N + 1;
    // 1e-15, built from factors every float type holds exactly.
    let milli = E::ONE / E::from_int(1000);
    let tiny = milli * milli * milli * milli * milli;
    let mut out = [E::ZERO; N];
    for (i, coef) in out.iter_mut().enumerate() {
        let c = E::from_int((i + 1) as i64);
        let ord = E::from_int(order as i64);
        // Theta-function series of the elliptic zeros.
        let (mut num, mut m, mut sign) = (E::ZERO, 0usize, E::ONE);
        loop {
            // Stop on the power alone: the sine is 0 whenever `order` divides `(2m + 1) c`,
            // with larger terms still to come. Negated, so a NaN `q` stops too.
            let p = powi(q, m * (m + 1));
            num = num + sign * p * (E::from_int((2 * m + 1) as i64) * c * E::PI / ord).scalar_sin();
            if !(p >= tiny) {
                break;
            }
            (m, sign) = (m + 1, -sign);
        }
        let num = num * q.scalar_sqrt().scalar_sqrt();
        let (mut den, mut m, mut sign) = (E::ZERO, 1usize, -E::ONE);
        loop {
            let p = powi(q, m * m);
            den = den + sign * p * (E::from_int((2 * m) as i64) * c * E::PI / ord).scalar_cos();
            if !(p >= tiny) {
                break;
            }
            (m, sign) = (m + 1, -sign);
        }
        let ww = num / (den + E::ONE / E::from_int(2));
        let ww2 = ww * ww;
        let x = ((E::ONE - ww2 * k) * (E::ONE - ww2 / k)).scalar_sqrt() / (E::ONE + ww2);
        *coef = (E::ONE - x) / (E::ONE + x);
    }
    out
}

/// One branch's first-order allpass sections over coefficients `first, first + 2, ...`
/// of `N`, at the low rate.
#[derive(Debug, Clone, Copy)]
struct Branches<V, const N: usize> {
    a: [V; N],
    x1: [V; N],
    y1: [V; N],
}

#[thermite::no_panic_all]
impl<V: FloatVector, const N: usize> Branches<V, N> {
    #[inline(always)]
    fn new<E: FloatElement>(coefs: [E; N]) -> Self
    where
        V: GenericVector<Element = E>,
    {
        let mut a = [V::ZERO; N];
        for i in 0..N {
            a[i] = V::splat(coefs[i]);
        }
        Self {
            a,
            x1: [V::ZERO; N],
            y1: [V::ZERO; N],
        }
    }

    /// Runs `x` through the sections `first, first + 2, ...`.
    #[inline(always)]
    fn chain(&mut self, first: usize, mut x: V) -> V {
        let mut i = first;
        while i < N {
            let y = self.a[i].mul_adde(x - self.y1[i], self.x1[i]);
            (self.x1[i], self.y1[i]) = (x, y);
            x = y;
            i += 2;
        }
        x
    }

    #[inline(always)]
    fn flush<P: Policy>(&mut self) {
        self.y1 = flush_n::<V, P, N>(self.y1);
    }

    #[inline(always)]
    fn reset(&mut self) {
        self.x1 = [V::ZERO; N];
        self.y1 = [V::ZERO; N];
    }
}

/// 2x interpolator: each input sample becomes two output samples (`[even, odd]` in
/// time order), lowpassed by the halfband with `N` coefficients.
#[derive(Debug, Clone, Copy)]
pub struct HalfbandUp<V, const N: usize> {
    b: Branches<V, N>,
}

#[thermite::no_panic_all]
impl<V: FloatVector, const N: usize> HalfbandUp<V, N> {
    /// From coefficients (ascending, as [`halfband_coefs`] returns them).
    #[inline(always)]
    pub fn new(coefs: [V::Element; N]) -> Self {
        Self { b: Branches::new(coefs) }
    }

    /// One input sample to two output samples.
    #[inline(always)]
    pub fn tick_p<P: Policy>(&mut self, x: V) -> [V; 2] {
        // Zero stuffing doubles the gain that G's 1/2 halves.
        let even = self.b.chain(0, x);
        let odd = self.b.chain(1, x);
        self.b.flush::<P>();
        [even, odd]
    }

    /// Clears the state.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.b.reset();
    }
}

/// 2x decimator: each pair of input samples (time order) becomes one output sample,
/// lowpassed by the halfband with `N` coefficients first.
#[derive(Debug, Clone, Copy)]
pub struct HalfbandDown<V, const N: usize> {
    b: Branches<V, N>,
}

#[thermite::no_panic_all]
impl<V: FloatVector, const N: usize> HalfbandDown<V, N> {
    /// From coefficients (ascending, as [`halfband_coefs`] returns them).
    #[inline(always)]
    pub fn new(coefs: [V::Element; N]) -> Self {
        Self { b: Branches::new(coefs) }
    }

    /// Two input samples (`[earlier, later]`) to one output: `$G$` evaluated at the later
    /// sample's time, `$\tfrac12 [A_0(u_{2n+1}) + A_1(u_{2n})]$`.
    #[inline(always)]
    pub fn tick_p<P: Policy>(&mut self, u: [V; 2]) -> V {
        self.tick_split_p::<P>(u).0
    }

    /// As [`tick_p`](Self::tick_p), also returning the complementary highpass band
    /// (`$|G|^2 + |H|^2 = 1$`): `(low, high)`.
    #[inline(always)]
    pub fn tick_split_p<P: Policy>(&mut self, u: [V; 2]) -> (V, V) {
        let a = self.b.chain(0, u[1]);
        let b = self.b.chain(1, u[0]);
        self.b.flush::<P>();
        ((a + b) * V::HALF, (a - b) * V::HALF)
    }

    /// Clears the state.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.b.reset();
    }
}

/// Runs an inner node at twice the sample rate between a [`HalfbandUp`] and a
/// [`HalfbandDown`] with `N` coefficients each. The IIR counterpart of
/// [`Oversampler`](super::Oversampler): a few samples of delay (frequency dependent,
/// about `$\sum_{i \text{ even}} (1 - a_i) / (1 + a_i)$` low-rate samples per direction
/// at DC), `2 N` multiplies per outer sample, and no buffers.
///
/// The inner node must be set up for twice the outer sample rate.
#[derive(Debug, Clone, Copy)]
pub struct IirOversampler<V, X, const N: usize> {
    /// The node run at twice the outer rate.
    pub inner: X,
    up: HalfbandUp<V, N>,
    down: HalfbandDown<V, N>,
}

#[thermite::no_panic_all]
impl<V: FloatVector, X, const N: usize> IirOversampler<V, X, N> {
    /// Around `inner`, with halfband coefficients from [`halfband_coefs`].
    #[inline(always)]
    pub fn new(inner: X, coefs: [V::Element; N]) -> Self {
        Self {
            inner,
            up: HalfbandUp::new(coefs),
            down: HalfbandDown::new(coefs),
        }
    }
}

impl<V: FloatVector, X: Node<V>, const N: usize> Node<V> for IirOversampler<V, X, N> {
    // The section chains are each N / 2 FMAs deep, and the inner node runs twice.
    const LATENCY: usize = 2 * X::LATENCY + 2 * N;
    const FMA_OPS: usize = 2 * X::FMA_OPS + 2 * N + 2;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        let [e, o] = self.up.tick_p::<P>(x);
        let z0 = self.inner.tick_p::<P>(e);
        let z1 = self.inner.tick_p::<P>(o);
        self.down.tick_p::<P>([z0, z1])
    }

    #[inline(always)]
    fn reset(&mut self) {
        self.up.reset();
        self.down.reset();
        self.inner.reset();
    }
}
