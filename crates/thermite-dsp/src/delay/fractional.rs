//! Fractional delays beyond the linear and cubic taps: Lagrange interpolation of any
//! order, the Thiran allpass, and (with the `alloc` feature) the Farrow structure,
//! [`TapFarrow`](super::TapFarrow), with designed (least-squares) or Lagrange branch filters.
//!
//! An FIR interpolator of order `N` reads `N + 1` consecutive samples and is most
//! accurate with the delay near the middle of them: from `(N - 1) / 2` to `(N + 1) / 2`
//! samples past the first for odd `N`, `N / 2 +- 1/2` for even `N` (T. I. Laakso, V.
//! Valimaki, M. Karjalainen and U. K. Laine, "Splitting the unit delay", IEEE Signal
//! Processing Magazine 13(1), 1996). The taps here move along the delay line so the
//! fractional part always lands there. A delay shorter than that centre is clamped to it.
//!
//! The FIR interpolators change smoothly with the delay and suit modulated delays
//! (chorus, vibrato, Doppler). The Thiran allpass has unit gain at every frequency but is
//! recursive: changing its delay quickly leaves transients, so it suits fixed or slowly
//! moving delays (tuning a waveguide).

use num_traits::NumCast;
use thermite::math::policy::Policy;
use thermite::prelude::*;

use super::LaneRing;
use crate::math::{flush_n, int};
use crate::node::{Node, Settle, SliceNode};

/// The `TAPS` Lagrange interpolation weights for a delay of `d` samples (per lane) past
/// the first of `TAPS` consecutive samples: `$h_n = \prod_{k \ne n} (d - k) / (n - k)$`,
/// the polynomial through the samples evaluated `d` back. They sum to 1 for any `d` and
/// are a unit impulse at integer `d` in `0..TAPS`. Products of `(d - k)` before and after
/// each `n` are shared, so the cost is linear in `TAPS`.
#[inline(always)]
#[thermite::no_panic]
pub fn lagrange<V: FloatVector, const TAPS: usize>(d: V) -> [V; TAPS] {
    // prefix[n] = prod_{k < n} (d - k), suffix built from the top.
    let mut h = [V::ONE; TAPS];
    let mut acc = V::ONE;
    let mut n = 0;
    while n < TAPS {
        h[n] = acc;
        acc *= d - count::<V>(n);
        n += 1;
    }
    let mut acc = V::ONE;
    let mut n = TAPS;
    while n > 0 {
        n -= 1;
        h[n] = h[n] * acc * V::splat(lagrange_weight::<V::Element>(n, TAPS - 1));
        acc *= d - count::<V>(n);
    }
    h
}

/// `$(-1)^{N-n} / (n! (N-n)!)$`, the barycentric weight of node `n` of `0..=N`.
#[inline(always)]
#[thermite::no_panic]
fn lagrange_weight<E: FloatElement>(n: usize, order: usize) -> E {
    let mut w = E::ONE;
    let mut k = 1;
    while k <= n {
        w = w / E::from_int(k as thermite::LargeInt);
        k += 1;
    }
    let mut k = 1;
    while k <= order - n {
        w = w / E::from_int(k as thermite::LargeInt);
        k += 1;
    }
    if (order - n) % 2 == 1 { -w } else { w }
}

#[inline(always)]
#[thermite::no_panic]
pub(super) fn count<V: FloatVector>(n: usize) -> V {
    V::splat(<V::Element as FloatElement>::from_int(n as thermite::LargeInt))
}

/// Where the taps start for a delay `d` and how far into them the delay falls: the
/// whole number of samples skipped (as a float) and the local delay, between `centre -
/// 1/2` and `centre + 1/2` with `centre = (TAPS - 1) / 2`.
#[inline(always)]
#[thermite::no_panic]
pub(super) fn split<V: FloatVector>(d: V, taps: usize) -> (V, V) {
    let centre = count::<V>(taps - 1) * V::HALF;
    let skip = (d - centre + V::HALF).floor();
    (skip, d - skip)
}

/// The shortest delay with every tap in the line: `centre - 1/2`.
#[inline(always)]
#[thermite::no_panic]
pub(super) fn shortest<V: FloatVector>(taps: usize) -> V {
    count::<V>(taps - 1) * V::HALF - V::HALF
}

/// Variable fractional delay by Lagrange interpolation over `TAPS` samples (order
/// `TAPS - 1`), each lane at its own `delay` (samples), clamped to `(TAPS - 2) / 2 ..= max`.
/// Order 1 is linear interpolation, order 3 is the usual cubic. The response is
/// maximally flat at DC: the error grows with frequency and is largest with the delay
/// half-way between samples (odd orders) or at the half-sample points (even orders).
pub struct TapLagrange<V, const TAPS: usize> {
    ring: LaneRing,
    /// Delay per lane, in samples.
    pub delay: V,
    lo: V,
    hi: V,
}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits, const TAPS: usize> TapLagrange<V, TAPS> {
    /// A tap reaching back up to `max_samples`, starting at the shortest delay.
    ///
    /// # Panics
    ///
    /// If `TAPS < 2`.
    #[inline(always)]
    #[may_panic]
    pub fn new(max_samples: usize) -> Self {
        assert!(TAPS >= 2, "at least two taps");
        let lo = shortest::<V>(TAPS);
        let (ring, max_samples) = LaneRing::for_delay(max_samples, TAPS + 1, TAPS);
        Self {
            ring,
            delay: lo,
            lo,
            hi: count::<V>(max_samples).max(lo),
        }
    }
}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits, const TAPS: usize> SliceNode<V> for TapLagrange<V, TAPS>
where
    <V::Bits as GenericVector>::Element: NumCast,
{
    const LATENCY: usize = 1;
    const FMA_OPS: usize = 4 * TAPS;

    #[inline(always)]
    fn buffer_len(&self) -> usize {
        self.ring.len::<V>()
    }

    // Checks the buffer once. `tick_unchecked_p` is the form with no panic.
    #[inline(always)]
    #[may_panic]
    fn tick_p<P: Policy>(&mut self, buf: &mut [V::Element], x: V) -> V {
        assert!(buf.len() >= self.ring.len::<V>(), "buffer shorter than the ring");
        // SAFETY: just checked.
        unsafe { self.tick_unchecked_p::<P>(buf, x) }
    }

    #[inline(always)]
    unsafe fn tick_unchecked_p<P: Policy>(&mut self, buf: &mut [V::Element], x: V) -> V {
        // SAFETY: `buf` holds the ring, per this function's contract.
        unsafe { self.ring.push_unchecked::<V>(buf, x) };
        let (skip, local) = split(self.delay.max(self.lo).min(self.hi), TAPS);
        let h = lagrange::<V, TAPS>(local);
        // SAFETY: `buf` holds the ring, as above, and the ring reaches `TAPS` samples.
        let y = unsafe { read::<V, TAPS>(&self.ring, buf, skip) };
        let mut out = V::ZERO;
        let mut n = 0;
        while n < TAPS {
            out = h[n].mul_adde(y[TAPS - 1 - n], out);
            n += 1;
        }
        out
    }

    #[inline(always)]
    #[may_panic]
    fn reset(&mut self, buf: &mut [V::Element]) {
        buf[..self.ring.len::<V>()].fill(V::Element::ZERO);
        self.ring.reset();
    }
}

/// `TAPS` consecutive samples per lane starting `skip` samples back from the newest,
/// oldest first (vector `r` holds the sample `skip + TAPS - 1 - r` back).
///
/// # Safety
///
/// `buf` holds the ring, which reaches `TAPS` samples.
#[inline(always)]
#[thermite::no_panic]
pub(super) unsafe fn read<V: FloatVectorWithBits, const TAPS: usize>(ring: &LaneRing, buf: &[V::Element], skip: V) -> [V; TAPS]
where
    <V::Bits as GenericVector>::Element: NumCast,
{
    let start = (V::Bits::splat(int(ring.position_u32().wrapping_sub(TAPS as u32 - 1))) - skip.cast::<V::Bits>())
        & V::Bits::splat(int(ring.mask_u32()));
    unsafe { ring.window::<V, TAPS>(buf, start) }
}

/// The Thiran allpass coefficients `$a_1 .. a_N$` (`$a_0 = 1$`) for a delay of `delay`
/// samples (per lane): the allpass `$z^{-N} A(z^{-1}) / A(z)$` with maximally flat group
/// delay at DC (J.-P. Thiran, "Recursive digital filters with maximally flat group
/// delay", IEEE Trans. Circuit Theory 18(6), 1971):
///
/// ```math
/// a_k = (-1)^k \binom{N}{k} \prod_{i=0}^{N} \frac{D - N + i}{D - N + k + i},
/// \qquad \frac{a_{k+1}}{a_k} = -\frac{(N - k)(D - N + k)}{(k + 1)(D + k + 1)}.
/// ```
///
/// Stable for `delay > N - 1`, most accurate from `N - 1/2` to `N + 1/2`.
#[inline(always)]
#[thermite::no_panic]
pub fn thiran<V: FloatVector, const N: usize>(delay: V) -> [V; N] {
    let mut a = [V::ZERO; N];
    let mut prev = V::ONE;
    let order = count::<V>(N);
    let mut k = 0;
    while k < N {
        let kk = count::<V>(k);
        let num = (order - kk) * (delay - order + kk);
        let den = (kk + V::ONE) * (delay + kk + V::ONE);
        prev = -(prev * num / den);
        a[k] = prev;
        k += 1;
    }
    a
}

/// Thiran allpass fractional delay of order `N`, `delay` samples per lane (see
/// [`thiran`]): `$y_n = \sum_{k=0}^{N} a_{N-k} x_{n-k} - \sum_{k=1}^{N} a_k y_{n-k}$`.
/// Unit gain at every frequency. The delay is exact at DC and flat around it. Move the
/// delay slowly ([`set_delay`](Self::set_delay) recomputes the coefficients, and the
/// state carries over).
#[derive(Debug, Clone, Copy)]
pub struct Thiran<V, const N: usize> {
    a: [V; N],
    x: [V; N],
    y: [V; N],
}

#[thermite::no_panic_all]
impl<V: FloatVector, const N: usize> Thiran<V, N> {
    /// A filter at rest delaying by `delay` samples per lane (`delay > N - 1`).
    #[inline(always)]
    pub fn new(delay: V) -> Self {
        Self {
            a: thiran::<V, N>(delay),
            x: [V::ZERO; N],
            y: [V::ZERO; N],
        }
    }

    /// Sets the delay, keeping the state.
    #[inline(always)]
    pub fn set_delay(&mut self, delay: V) {
        self.a = thiran::<V, N>(delay);
    }

    /// The coefficients `$a_1 .. a_N$`.
    #[inline(always)]
    pub fn coefficients(&self) -> [V; N] {
        self.a
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector, const N: usize> Node<V> for Thiran<V, N> {
    const LATENCY: usize = 4 * N;
    const FMA_OPS: usize = 2 * N;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        // Numerator a_N, a_{N-1}, ..., a_0 = 1 on x_n, x_{n-1}, ..., x_{n-N}.
        let mut out = if N > 0 { self.a[N - 1] * x } else { x };
        let mut k = 1;
        while k <= N {
            let b = if k == N { V::ONE } else { self.a[N - 1 - k] };
            out = b.mul_adde(self.x[k - 1], out);
            out = self.a[k - 1].nmul_adde(self.y[k - 1], out);
            k += 1;
        }
        let mut k = N;
        while k > 1 {
            self.x[k - 1] = self.x[k - 2];
            self.y[k - 1] = self.y[k - 2];
            k -= 1;
        }
        if N > 0 {
            self.x[0] = x;
            self.y[0] = out;
            self.y = flush_n::<V, P, N>(self.y);
        }
        out
    }

    #[inline(always)]
    fn reset(&mut self) {
        (self.x, self.y) = ([V::ZERO; N], [V::ZERO; N]);
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector, const N: usize> Settle<V> for Thiran<V, N> {
    /// Unit gain at DC: every past input and output equals `x`.
    #[inline(always)]
    fn settle(&mut self, x: V) -> V {
        (self.x, self.y) = ([x; N], [x; N]);
        x
    }
}

