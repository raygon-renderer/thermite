//! The step sequence of the branchless knot search, proved to keep every probe on a real
//! segment whatever the lanes compare. The file is integer-only so a Creusot harness can
//! include it; the contracts are `cfg_attr(thermite_creusot, ..)` and vanish from every
//! other build.

#[cfg(thermite_creusot)]
use creusot_std::prelude::*;

/// The lanes of one search, each at its own `base`.
pub(crate) trait Lanes {
    /// Lane `l`'s base. The proof holds for every `l`.
    #[cfg(thermite_creusot)]
    #[logic]
    fn base(self, l: Int) -> Int;

    /// The number of segments.
    #[cfg(thermite_creusot)]
    #[logic]
    fn segments(self) -> Int;

    /// Compares each lane against knot `base + half`, and moves its base there or leaves it.
    ///
    /// # Safety
    /// `base + half < segments` in every lane.
    #[cfg_attr(thermite_creusot,
        requires(forall<l: Int> 0 <= self.base(l) && self.base(l) + half@ < self.segments()),
        ensures((^self).segments() == self.segments()),
        ensures(forall<l: Int> (^self).base(l) == self.base(l) || (^self).base(l) == self.base(l) + half@),
    )]
    unsafe fn probe(&mut self, half: usize);
}

/// Binary search from base 0: `ceil(log2 segments)` probes, the same for every lane.
/// Every base ends below `segments`.
///
/// # Safety
/// `lanes` searches `segments >= 1` segments and starts with every base at 0.
#[cfg_attr(thermite_creusot,
    requires(segments@ >= 1 && lanes.segments() == segments@),
    requires(forall<l: Int> lanes.base(l) == 0),
    ensures((^lanes).segments() == segments@),
    ensures(forall<l: Int> 0 <= (^lanes).base(l) && (^lanes).base(l) < segments@),
)]
#[inline(always)]
pub(crate) unsafe fn search<L: Lanes>(lanes: &mut L, segments: usize) {
    // Each lane's answer is in [base, base + len).
    let mut len = segments;
    #[cfg_attr(thermite_creusot, invariant(lanes.segments() == segments@ && len@ >= 1))]
    #[cfg_attr(thermite_creusot, invariant(forall<l: Int> 0 <= lanes.base(l) && lanes.base(l) + len@ <= segments@))]
    while len > 1 {
        let half = len / 2;
        unsafe { lanes.probe(half) };
        len -= half;
    }
}
