//! FIR filtering with one filter per lane (voice).

use thermite::math::policy::Policy;
use thermite::prelude::*;

use crate::node::SliceNode;

/// One FIR of up to `len` taps per lane, lanes = voices: each voice has its own taps
/// (e.g. noise beds shaped to different spectra by
/// [`fir_from_psd`](crate::design::fir_from_psd)). `len` FMAs per sample per vector of
/// voices, in four independent chains.
///
/// Memory, in the caller's buffer ([`buffer_len`](SliceNode::buffer_len)): the taps,
/// stored reversed so a dot product with the history runs oldest to newest, then a
/// doubled history (each sample written twice, `len` rows apart) so the last `len`
/// samples are always one contiguous window. Load taps with
/// [`set_taps`](Self::set_taps). [`SliceNode::reset`] (and the adapters'
/// [`Owned::reset`](crate::node::Owned::reset) /
/// [`Borrowed::reset`](crate::node::Borrowed::reset)) zeroes the history and rewinds the
/// write position. The taps survive.
#[derive(Debug, Clone, Copy)]
pub struct LaneFir {
    len: usize,
    pos: usize,
}

impl LaneFir {
    /// A filter of `len` taps per lane (all zero until set).
    ///
    /// # Panics
    ///
    /// If `len` is zero.
    #[inline(always)]
    pub fn new(len: usize) -> Self {
        assert!(len > 0, "at least one tap");
        Self { len, pos: 0 }
    }

    /// Taps per lane.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Always `false`: [`new`](Self::new) rejects zero taps.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Loads `taps` (`len` or fewer, the rest zero) as lane `lane`'s filter, for
    /// vectors `V`.
    ///
    /// # Panics
    ///
    /// If `taps` is longer than `len` or `lane` is out of range.
    #[inline(always)]
    pub fn set_taps<V: GenericVector>(&self, buf: &mut [V::Element], lane: usize, taps: &[V::Element]) {
        let lanes = V::LANES;
        assert!(
            taps.len() <= self.len && lane < lanes,
            "too many taps or lane out of range"
        );
        let zero = V::default().extractv(0);
        for k in 0..self.len {
            buf[(self.len - 1 - k) * lanes + lane] = if k < taps.len() { taps[k] } else { zero };
        }
    }
}

impl<V: FloatVector> SliceNode<V> for LaneFir {
    // The four chains' sum. The history write is the only recurrence.
    const LATENCY: usize = 4;
    const FMA_OPS: usize = 16;

    #[inline(always)]
    fn buffer_len(&self) -> usize {
        3 * self.len * V::LANES
    }

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, buf: &mut [V::Element], x: V) -> V {
        let (l, len) = (V::LANES, self.len);
        let (taps, hist) = buf.split_at_mut(len * l);
        let hist = &mut hist[..2 * len * l];
        x.copy_to_slice(&mut hist[self.pos * l..][..l]);
        x.copy_to_slice(&mut hist[(self.pos + len) * l..][..l]);
        let (taps, window) = (&taps[..len * l], &hist[(self.pos + 1) * l..][..len * l]);
        let mut acc = [V::ZERO; 4];
        let mut k = 0;
        while k + 4 <= len {
            for j in 0..4 {
                let at = (k + j) * l;
                acc[j] = V::from_slice(&taps[at..][..l]).mul_adde(V::from_slice(&window[at..][..l]), acc[j]);
            }
            k += 4;
        }
        while k < len {
            acc[0] = V::from_slice(&taps[k * l..][..l]).mul_adde(V::from_slice(&window[k * l..][..l]), acc[0]);
            k += 1;
        }
        self.pos = if self.pos + 1 == len { 0 } else { self.pos + 1 };
        (acc[0] + acc[1]) + (acc[2] + acc[3])
    }

    #[inline(always)]
    fn reset(&mut self, buf: &mut [V::Element]) {
        let l = V::LANES;
        buf[self.len * l..3 * self.len * l].fill(V::Element::ZERO);
        self.pos = 0;
    }
}
