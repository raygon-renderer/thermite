//! Moving mean, variance and RMS over the last `W` samples, lanes = channels.

use alloc::vec;
use alloc::vec::Vec;

use thermite::math::policy::Policy;
use thermite::prelude::*;

use crate::policy::{DefaultDspPolicy, two_sum};

/// Mean, variance and RMS of each lane's last `W` samples (fewer at the start: the
/// statistics cover the samples seen so far).
///
/// Each sample updates the mean and the sum of squared deviations in O(1) by the sliding
/// form of Welford's update (B. P. Welford, "Note on a method for calculating corrected
/// sums of squares and products", Technometrics 4(3), 1962): with `o` leaving and `x`
/// entering, `$\bar x' = \bar x + (x - o) / W$` and `$M' = M + (x - o)(x - \bar x' + o - \bar
/// x)$`, which never forms the cancelling `$\sum x^2 - W \bar x^2$`. Rounding still
/// accumulates over a long run, so every `W` samples the window is summed again exactly
/// (two passes), which bounds the error to that of one window.
///
/// Under `Best` precision ([`push_p`](Self::push_p)) the window sum is kept as an
/// unevaluated pair (Neumaier's compensated summation with error-free 2Sum), so the mean
/// is the exact window sum to within a few ulps, rounded once by the division, and the
/// sum of squared deviations is accumulated with the same compensation. Vectors without
/// bit access (composite types) run the same update uncompensated.
#[derive(Debug, Clone)]
pub struct MovingStats<V> {
    ring: Vec<V>,
    pos: usize,
    count: usize,
    since: usize,
    mean: V,
    m2: V,
    inv_w: V,
    /// `Best` only: the window sum `sum + sum_lo`, and the low part of `m2`.
    sum: V,
    sum_lo: V,
    m2_lo: V,
    /// `sum` / `sum_lo` describe the current window (a push below `Best` leaves them stale).
    sum_valid: bool,
}

#[thermite::no_panic_all]
impl<V: FloatVector> MovingStats<V> {
    /// Statistics over windows of `window` samples, empty.
    ///
    /// # Panics
    ///
    /// If `window` is zero.
    #[inline(always)]
    #[may_panic]
    pub fn new(window: usize) -> Self {
        assert!(window > 0, "window must be nonzero");
        Self {
            ring: vec![V::ZERO; window],
            pos: 0,
            count: 0,
            since: 0,
            mean: V::ZERO,
            m2: V::ZERO,
            inv_w: V::ONE / V::splat(<V::Element as FloatElement>::from_int(window as thermite::LargeInt)),
            sum: V::ZERO,
            sum_lo: V::ZERO,
            m2_lo: V::ZERO,
            sum_valid: true,
        }
    }

    /// Adds a sample per lane, under [`DefaultDspPolicy`].
    #[inline(always)]
    pub fn push(&mut self, x: V) {
        self.push_p::<DefaultDspPolicy>(x);
    }

    /// [`push`](Self::push) under policy `P`.
    ///
    /// - `Best` and `Reference`: the compensated form (see the type docs). The mean is
    ///   within a few ulps of the exact window mean, independent of `W`.
    /// - `Average` (the default): the sliding Welford update, multiplying by a cached
    ///   `1 / W` (exact when `W` is a power of two). The error is dominated by the drift of
    ///   the running update between resyncs, about `3 W eps` times the signal scale.
    /// - `Medium` and `Worst`: as `Average`, resyncing every `16 W` samples instead of every
    ///   `W`, so the drift bound grows 16-fold.
    #[inline(always)]
    pub fn push_p<P: Policy>(&mut self, x: V) {
        if crate::policy::accurate::<P>() {
            self.push_compensated(x);
            return;
        }
        self.sum_valid = false;
        let w = self.ring.len();
        // `pos < w` always, so the early return is never taken.
        let Some(slot) = self.ring.get_mut(self.pos) else { return };
        let old = core::mem::replace(slot, x);
        self.pos = if self.pos + 1 == w { 0 } else { self.pos + 1 };
        if self.count < w {
            // Growing: Welford's insertion.
            self.count += 1;
            let n = V::splat(<V::Element as FloatElement>::from_int(self.count as thermite::LargeInt));
            let d = x - self.mean;
            self.mean += d / n;
            self.m2 = d.mul_adde(x - self.mean, self.m2);
        } else {
            let mean = self.mean;
            self.mean = (x - old).mul_adde(self.inv_w, mean);
            self.m2 = (x - old).mul_adde((x - self.mean) + (old - mean), self.m2);
        }
        self.since += 1;
        let every = if crate::policy::crude::<P>() { 16 * w } else { w };
        // A non-finite sample poisons the running values: sum again as soon as it leaves.
        if self.since >= every || !old.is_finite().all() {
            self.resync();
        }
    }

    /// The `Best` update: the window sum and `m2` as compensated pairs.
    #[inline(always)]
    fn push_compensated(&mut self, x: V) {
        if !self.sum_valid {
            self.resync();
        }
        let w = self.ring.len();
        // `pos < w` always, so the early return is never taken.
        let Some(slot) = self.ring.get_mut(self.pos) else { return };
        let old = core::mem::replace(slot, x);
        self.pos = if self.pos + 1 == w { 0 } else { self.pos + 1 };
        let mean = self.mean;
        let (s, e1) = two_sum(self.sum, x);
        let growing = self.count < w;
        let (s, e2) = if growing { (s, V::ZERO) } else { two_sum(s, -old) };
        self.sum = s;
        self.sum_lo += e1 + e2;
        if growing {
            self.count += 1;
        }
        let n = V::splat(<V::Element as FloatElement>::from_int(self.count as thermite::LargeInt));
        self.mean = (self.sum + self.sum_lo) / n;
        // Welford's insertion while growing, the sliding update once full.
        let inc = if growing { (x - mean) * (x - self.mean) } else { (x - old) * ((x - self.mean) + (old - mean)) };
        let (m, e) = two_sum(self.m2, inc);
        self.m2 = m;
        self.m2_lo += e;
        self.since += 1;
        if self.since >= w || !old.is_finite().all() {
            self.resync();
        }
    }

    /// Recomputes the statistics from the window exactly (two passes).
    #[inline(always)]
    pub fn resync(&mut self) {
        moving_resync::<V>(self);
    }

    /// Samples in the window so far.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.count
    }

    /// No samples yet.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// The window mean.
    #[inline(always)]
    pub fn mean(&self) -> V {
        self.mean
    }

    /// The window variance with `ddof` degrees of freedom removed (0: population, 1:
    /// sample), NaN when no degrees of freedom remain.
    #[inline(always)]
    pub fn variance(&self, ddof: usize) -> V {
        if self.count <= ddof {
            return V::splat(V::Element::ZERO / V::Element::ZERO);
        }
        let d = V::splat(<V::Element as FloatElement>::from_int(self.count as thermite::LargeInt - ddof as thermite::LargeInt));
        // Not `max`, which can turn a NaN into 0.
        let m2 = self.m2 + self.m2_lo;
        m2.cmp_lt(V::ZERO).select(V::ZERO, m2) / d
    }

    /// The window RMS, `$\sqrt{\sigma^2 + \bar x^2}$`.
    #[inline(always)]
    pub fn rms(&self) -> V {
        // Scaled hypot of the mean and standard deviation: no overflow or underflow.
        let sd = self.variance(0).sqrt();
        let am = self.mean.abs();
        let m = am.max(sd);
        let (a, b) = (self.mean / m, sd / m);
        m.cmp_eq(V::ZERO).select(V::ZERO, m * a.mul_adde(a, b * b).sqrt())
    }
}

#[thermite::dispatch(V, outline)]
#[thermite::no_panic]
fn moving_resync<V: FloatVector>(s: &mut MovingStats<V>) {
    s.since = 0;
    let w = s.ring.len();
    let count = s.count;
    // The live samples are the last `count`, ending before `pos`: oldest first, the run
    // from `start` to the end of the ring, then the wrapped run from 0.
    // `w > 0`, `pos < w` and `count <= w` always, so neither fallback below is taken:
    // the spellings only keep a bounds-check panic out of the kernel.
    if w == 0 {
        return;
    }
    let start = (s.pos + w).wrapping_sub(count) % w;
    let ring = s.ring.as_slice();
    let (head, wrapped): (&[V], &[V]) = if start + count <= w {
        (ring.get(start..start + count).unwrap_or(&[]), &[])
    } else {
        (ring.get(start..).unwrap_or(&[]), ring.get(..start + count - w).unwrap_or(&[]))
    };
    // Compensated: `sum` is the plain running sum (2Sum's high word), `lo` its error.
    let (mut sum, mut lo) = (V::ZERO, V::ZERO);
    for &v in head {
        let (t, e) = two_sum(sum, v);
        (sum, lo) = (t, lo + e);
    }
    for &v in wrapped {
        let (t, e) = two_sum(sum, v);
        (sum, lo) = (t, lo + e);
    }
    (s.sum, s.sum_lo, s.m2_lo, s.sum_valid) = (sum, lo, V::ZERO, true);
    let n = V::splat(<V::Element as FloatElement>::from_int(count.max(1) as thermite::LargeInt));
    let mean = sum / n;
    let (mut m2, mut corr) = (V::ZERO, V::ZERO);
    for &v in head {
        let d = v - mean;
        m2 = d.mul_adde(d, m2);
        corr += d;
    }
    for &v in wrapped {
        let d = v - mean;
        m2 = d.mul_adde(d, m2);
        corr += d;
    }
    // Second-pass correction for the mean's rounding.
    s.mean = mean + corr / n;
    let m2 = (corr * corr).nmul_adde(V::ONE / n, m2);
    s.m2 = m2.cmp_lt(V::ZERO).select(V::ZERO, m2);
}
