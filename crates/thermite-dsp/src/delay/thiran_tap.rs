//! A Thiran allpass tap on a delay line, for modulated delays.

use num_traits::NumCast;
use thermite::math::policy::Policy;
use thermite::prelude::*;

use super::LaneRing;
use super::fractional::{count, read, thiran};
use crate::math::flush_n;
use crate::node::SliceNode;

/// Variable fractional delay by a Thiran allpass of order `N` reading a delay line, each
/// lane at its own `delay` (samples), clamped to `N - 1/2 ..= max`. The delay splits into
/// a whole number of samples `K` and a local delay `$D \in [N - 1/2, N + 1/2)$` for the
/// allpass (J.-P. Thiran, "Recursive digital filters with maximally flat group delay",
/// IEEE Trans. Circuit Theory 18(6), 1971):
///
/// ```math
/// y_n = \sum_{k=0}^{N} a_{N-k}(D)\, x_{n-K-k} - \sum_{k=1}^{N} a_k(D)\, y_{n-k}.
/// ```
///
/// The feed-forward samples are read from the line at the current `K` every sample, so
/// when the delay crosses a whole sample (`K` steps, `D` jumps by one) the allpass sees
/// the input it would have seen had it always run at the new `K`. Only its own past
/// outputs carry over, and they belong to a continuous total delay. A plain
/// [`Thiran`](super::Thiran) fed from an integer tap instead keeps the old feed-forward
/// history, which is a sample out of step after the crossing: the deviation from the
/// steady response then has the size of a one-sample difference of the input, a click
/// near the top of the band. Either way the allpass is recursive, so a moving delay
/// leaves a transient proportional to its rate of change. FIR interpolators
/// ([`TapLagrange`](super::TapLagrange), [`TapFarrow`](super::TapFarrow)) have none.
pub struct TapThiran<V, const N: usize> {
    ring: LaneRing,
    /// Delay per lane, in samples.
    pub delay: V,
    y: [V; N],
    lo: V,
    hi: V,
}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits, const N: usize> TapThiran<V, N> {
    /// A tap reaching back up to `max_samples`, starting at the shortest delay.
    ///
    /// # Panics
    ///
    /// If `N` is 0.
    #[inline(always)]
    #[may_panic]
    pub fn new(max_samples: usize) -> Self {
        assert!(N >= 1, "order at least 1");
        let lo = count::<V>(N) - V::HALF;
        let (ring, max_samples) = LaneRing::for_delay(max_samples, N + 2, N + 1);
        Self {
            ring,
            delay: lo,
            y: [V::ZERO; N],
            lo,
            hi: count::<V>(max_samples).max(lo),
        }
    }
}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits, const N: usize> SliceNode<V> for TapThiran<V, N>
where
    <V::Bits as GenericVector>::Element: NumCast,
{
    const LATENCY: usize = 4 * N;
    const FMA_OPS: usize = 4 * N + 2;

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
        let d = self.delay.max(self.lo).min(self.hi);
        let skip = (d - count::<V>(N) + V::HALF).floor();
        let a = thiran::<V, N>(d - skip);
        // SAFETY: `buf` holds the ring, as above, and the ring reaches `N + 1` samples. `near[r]`
        // is the sample `skip + N - 1 - r` back, `far[0]` the one `skip + N` back.
        let (near, far) = unsafe {
            (
                read::<V, N>(&self.ring, buf, skip),
                read::<V, 1>(&self.ring, buf, skip + count::<V>(N)),
            )
        };
        // b_k = a_{N-k} on the sample skip + k back, a_0 = 1 on the oldest.
        let mut out = far[0];
        let mut k = 0;
        while k < N {
            out = a[N - 1 - k].mul_adde(near[N - 1 - k], out);
            out = a[k].nmul_adde(self.y[k], out);
            k += 1;
        }
        let mut k = N - 1;
        while k > 0 {
            self.y[k] = self.y[k - 1];
            k -= 1;
        }
        self.y[0] = out;
        self.y = flush_n::<V, P, N>(self.y);
        out
    }

    #[inline(always)]
    #[may_panic]
    fn reset(&mut self, buf: &mut [V::Element]) {
        buf[..self.ring.len::<V>()].fill(V::Element::ZERO);
        self.ring.reset();
        self.y = [V::ZERO; N];
    }
}
