//! FIR filtering with one filter per lane (voice).

use thermite::math::policy::Policy;
use thermite::prelude::*;

use super::lane_fir_index::LaneFirIndex;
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
    /// Write position and layout; the unchecked accesses trust it.
    index: LaneFirIndex,
}

#[thermite::no_panic_all]
impl LaneFir {
    /// A filter of `len` taps per lane (all zero until set).
    ///
    /// # Panics
    ///
    /// If `len` is zero.
    #[inline(always)]
    #[may_panic]
    pub fn new(len: usize) -> Self {
        assert!(len > 0, "at least one tap");
        Self {
            index: LaneFirIndex::new(len),
        }
    }

    /// Taps per lane.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.index.len()
    }

    /// Always `false`: [`new`](Self::new) rejects zero taps.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.index.len() == 0
    }

    /// Loads `taps` (`len` or fewer, the rest zero) as lane `lane`'s filter, for
    /// vectors `V`.
    ///
    /// # Panics
    ///
    /// If `taps` is longer than `len` or `lane` is out of range.
    #[inline(always)]
    #[may_panic]
    pub fn set_taps<V: GenericVector>(&self, buf: &mut [V::Element], lane: usize, taps: &[V::Element]) {
        let (lanes, len) = (V::LANES, self.index.len());
        assert!(
            taps.len() <= len && lane < lanes,
            "too many taps or lane out of range"
        );
        let zero = V::default().extractv(0);
        for k in 0..len {
            buf[(len - 1 - k) * lanes + lane] = if k < taps.len() { taps[k] } else { zero };
        }
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> SliceNode<V> for LaneFir {
    // The four chains' sum. The history write is the only recurrence.
    const LATENCY: usize = 4;
    const FMA_OPS: usize = 16;

    #[inline(always)]
    fn buffer_len(&self) -> usize {
        self.index.buffer_len_for(V::LANES)
    }

    // Indexes the caller's buffer, checked. `tick_unchecked_p` is the form with no panic.
    #[inline(always)]
    #[may_panic]
    fn tick_p<P: Policy>(&mut self, buf: &mut [V::Element], x: V) -> V {
        let (l, len) = (V::LANES, self.index.len());
        let buf = &mut buf[..self.index.buffer_len_for(l)];
        let (row, copy) = self.index.newest(l);
        x.copy_to_slice(&mut buf[row..][..l]);
        x.copy_to_slice(&mut buf[copy..][..l]);
        let (taps, window) = (&buf[..len * l], &buf[self.index.window(l)..][..len * l]);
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
        self.index.advance();
        (acc[0] + acc[1]) + (acc[2] + acc[3])
    }

    #[inline(always)]
    unsafe fn tick_unchecked_p<P: Policy>(&mut self, buf: &mut [V::Element], x: V) -> V {
        let (l, len) = (V::LANES, self.index.len());
        let taps = buf.as_mut_ptr();
        // SAFETY (every access below): `buf` holds `buffer_len` elements per this
        // function's contract, which therefore did not saturate (no buffer holds
        // `usize::MAX` of them). The two history rows from `newest`, the `len` rows from
        // `window` and each `row(k)` (`k < len`) of the taps and of the window then end
        // inside it (proved in `lane_fir_index`).
        let window = unsafe {
            let (row, copy) = self.index.newest(l);
            x.store_unaligned(taps.add(row));
            x.store_unaligned(taps.add(copy));
            taps.add(self.index.window(l))
        };
        let mut acc = [V::ZERO; 4];
        let mut k = 0;
        while k + 4 <= len {
            for j in 0..4 {
                let at = self.index.row(l, k + j);
                acc[j] = unsafe { V::load_unaligned(taps.add(at)).mul_adde(V::load_unaligned(window.add(at)), acc[j]) };
            }
            k += 4;
        }
        while k < len {
            let at = self.index.row(l, k);
            acc[0] = unsafe { V::load_unaligned(taps.add(at)).mul_adde(V::load_unaligned(window.add(at)), acc[0]) };
            k += 1;
        }
        self.index.advance();
        (acc[0] + acc[1]) + (acc[2] + acc[3])
    }

    #[inline(always)]
    #[may_panic]
    fn reset(&mut self, buf: &mut [V::Element]) {
        let (start, end) = self.index.history(V::LANES);
        buf[start..end].fill(V::Element::ZERO);
        self.index.rewind();
    }
}
