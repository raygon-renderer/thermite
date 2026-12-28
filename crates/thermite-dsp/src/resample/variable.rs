//! Variable-rate playback with cubic interpolation.
//!
//! Pulling samples from an inner generator node as the read position advances would
//! need a different number of inner ticks per lane, which one inner node cannot do. The
//! source is instead a shared table, or a ring the caller keeps filled, that every lane
//! reads at its own position and speed. fundsp's `Resample` pulls from an inner node
//! instead.

use num_traits::NumCast;
use thermite::element::FloatElementWithBits;
use thermite::math::policy::Policy;
use thermite::prelude::*;

use crate::math::spline;
use crate::node::Node;

/// Reads a shared table at a per-lane position that advances by the per-lane speed (the
/// node input, clamped below at 0, where 1 is the table's own rate), with a cubic
/// (Catmull-Rom) read: at position `i + d`, `spline(s[i - 1], s[i], s[i + 1], s[i + 2],
/// d)`. As in fundsp the position advances before the read. fundsp starts at
/// position 1 (its first output is at `1 + speed`).
///
/// Looping voices wrap modulo the table length (the table is a ring). One-shot voices
/// read 0 outside the table and park at its end. Positions are an integer index plus a
/// fraction, so the fraction keeps full precision however long the table. A speed must
/// stay below the table length; past it, a looping read that lands outside the table
/// reads entry 0 (as does a NaN position, whose output is NaN anyway).
#[derive(Debug, Clone, Copy)]
pub struct Resample<'a, V: GenericVector> {
    table: &'a [V::Element],
    len: V,
    index: V,
    frac: V,
    looping: bool,
    start: V,
}

#[thermite::no_panic_all]
impl<'a, V: FloatVectorWithBits> Resample<'a, V> {
    /// Voices at position `start` (table samples, per lane, where fundsp's is 1).
    ///
    /// # Panics
    ///
    /// If `table` is empty or longer than the element type counts exactly.
    #[inline(always)]
    #[may_panic]
    pub fn new(table: &'a [V::Element], start: V, looping: bool) -> Self {
        let bits = <V::Element as FloatElementWithBits>::MANTISSA_BITS + 1;
        assert!(!table.is_empty(), "empty table");
        assert!(
            bits >= usize::BITS || table.len() <= 1usize << bits,
            "table longer than the element type counts exactly"
        );
        let len = V::splat(V::Element::from_int(table.len() as thermite::LargeInt));
        let mut r = Self {
            table,
            len,
            index: V::ZERO,
            frac: V::ZERO,
            looping,
            start,
        };
        r.restart(V::ZERO.cmp_eq(V::ZERO), start);
        r
    }

    /// Moves the lanes in `m` to position `start`.
    #[inline(always)]
    pub fn restart(&mut self, m: V::Mask, start: V) {
        let start = if self.looping {
            start - (start / self.len).floor() * self.len
        } else {
            start.max(V::ZERO)
        };
        let index = start.floor();
        self.index = m.select(index, self.index);
        self.frac = m.select(start - index, self.frac);
    }

    /// Each lane's position in table samples.
    #[inline(always)]
    pub fn position(&self) -> V {
        self.index + self.frac
    }

    /// Sample `index + offset` per lane: wrapped when looping, else 0 outside the table.
    /// A looping lane whose index is NaN or still outside the table after one wrap (a NaN
    /// or too-fast speed) reads entry 0.
    #[inline(always)]
    fn sample(&self, offset: V) -> V
    where
        <V::Bits as GenericVector>::Element: NumCast,
        V::Bits: VectorIndices<V>,
    {
        let i = self.index + offset;
        if self.looping {
            let i = i.cmp_lt(V::ZERO).select(i + self.len, i);
            let i = i.cmp_ge(self.len).select(i - self.len, i);
            let inside = i.cmp_ge(V::ZERO) & i.cmp_lt(self.len);
            // Every index is in bounds after the select, so nothing is zeroed.
            V::gather_or_zero(self.table, inside.select(i, V::ZERO).cast::<V::Bits>())
        } else {
            let inside = i.cmp_ge(V::ZERO) & i.cmp_lt(self.len);
            // Lanes outside (NaN included) are sent to index `len`, which reads 0.
            V::gather_or_zero(self.table, inside.select(i, self.len).cast::<V::Bits>())
        }
    }
}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits> Node<V> for Resample<'_, V>
where
    <V::Bits as GenericVector>::Element: NumCast,
    V::Bits: VectorIndices<V>,
{
    // The fraction's add, floor and subtract recur, with four gathers per sample.
    const LATENCY: usize = 9;
    const FMA_OPS: usize = 12;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, speed: V) -> V {
        let f = self.frac + speed.max(V::ZERO);
        let carry = f.floor();
        self.frac = f - carry;
        let index = self.index + carry;
        // A speed below the length carries less than one wrap. One-shot voices park
        // where all four reads are past the end.
        self.index = if self.looping {
            index.cmp_ge(self.len).select(index - self.len, index)
        } else {
            index.min(self.len + V::ONE)
        };
        spline(
            self.sample(-V::ONE),
            self.sample(V::ZERO),
            self.sample(V::ONE),
            self.sample(V::TWO),
            self.frac,
        )
    }

    /// Moves every voice back to the start position given at construction.
    #[inline(always)]
    fn reset(&mut self) {
        self.restart(V::ZERO.cmp_eq(V::ZERO), self.start);
    }
}
