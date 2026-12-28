//! Hard-synced sawtooth with PolyBLEP correction of both discontinuities.

use thermite::math::policy::Policy;
use thermite::prelude::*;

use thermite_dsp::node::Node;

/// Hard-synced PolyBLEP sawtooth: a slave sawtooth (frequency = the node input) whose
/// phase restarts at 0 whenever a master phase (frequency [`master_hz`](Self::master_hz))
/// wraps. Sweeping the slave above the master moves the formant-like peak of the classic
/// sync sound.
///
/// Every jump of height `h` at a fraction `d` of a sample before sample `n + 1` adds the
/// two-sample PolyBLEP residual `h d^2 / 2` to sample `n` and `-h (1 - d)^2 / 2` to
/// sample `n + 1` (V. Valimaki and A. Huovilainen, "Antialiasing oscillators in
/// subtractive synthesis", IEEE Signal Processing Magazine 24(2), 2007). The jumps are
/// the slave's own wrap (`h = -2`) and the sync reset (`h = -2 p`, `p` the slave phase at
/// the reset instant), each placed at its exact sub-sample time, so the reset's
/// correction is as accurate as the wrap's. Without a sync (master at 0 Hz) the output is
/// [`PolySaw`](super::PolySaw)'s.
///
/// Both frequencies must stay below half the sample rate.
#[derive(Debug, Clone, Copy)]
pub struct SyncSaw<V> {
    /// Master frequency in Hz per lane. Its phase restarts the slave on every wrap.
    pub master_hz: V,
    slave: V,
    master: V,
    pending: V,
    sample_duration: V,
    slave0: V,
    master0: V,
}

#[thermite::no_panic_all]
impl<V: FloatVector> SyncSaw<V> {
    /// A slave at `phase` and a master at `master_phase` (both in cycles), the master at
    /// `master_hz` Hz.
    #[inline(always)]
    pub fn new(sample_rate: V, master_hz: V, phase: V, master_phase: V) -> Self {
        Self {
            master_hz,
            slave: phase,
            master: master_phase,
            pending: V::ZERO,
            sample_duration: V::ONE / sample_rate,
            slave0: phase,
            master0: master_phase,
        }
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> Node<V> for SyncSaw<V> {
    // Both phases recur through an add, a compare and a blend.
    const LATENCY: usize = 12;
    const FMA_OPS: usize = 20;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, hz: V) -> V {
        let (s, m) = (self.slave, self.master);
        let ds = hz * self.sample_duration;
        let dm = self.master_hz * self.sample_duration;
        let y = s.mul_adde(V::TWO, -V::ONE) + self.pending;

        // Master wrap in (n, n + 1]: `dm_after` samples before n + 1.
        let m_next = m + dm;
        let sync = m_next.cmp_ge(V::ONE);
        let dm_after = sync.select((m_next - V::ONE) / dm, V::ZERO);

        // The slave runs until the reset instant (or n + 1), wrapping at most once.
        let s_end = ds.mul_adde(V::ONE - dm_after, s);
        let wrap = s_end.cmp_ge(V::ONE);
        let dn_after = wrap.select((s + ds - V::ONE) / ds, V::ZERO);
        let s_at = wrap.select(s_end - V::ONE, s_end);

        // Residuals: wrap h = -2, reset h = -2 s_at.
        let (wn, wd) = (V::ONE - dn_after, V::ONE - dm_after);
        let pre = wrap.select(dn_after * dn_after, V::ZERO) + sync.select(s_at * dm_after * dm_after, V::ZERO);
        let post = wrap.select(wn * wn, V::ZERO) + sync.select(s_at * wd * wd, V::ZERO);

        self.pending = post;
        self.slave = sync.select(ds * dm_after, s_at);
        self.master = m_next - m_next.floor();
        y - pre
    }

    #[inline(always)]
    fn reset(&mut self) {
        (self.slave, self.master, self.pending) = (self.slave0, self.master0, V::ZERO);
    }
}
