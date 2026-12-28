//! Table playback: voices reading one shared table (a sample, a noise table, a
//! single-cycle wave) at their own positions and speeds, by gather.

use num_traits::NumCast;
use thermite::element::FloatElementWithBits;
use thermite::math::policy::Policy;
use thermite::prelude::*;

use crate::node::Node;

/// Plays a shared table, one voice per lane, with linear interpolation: lane `i` reads
/// position `start_i + n speed_i` (in table samples) on its `n`-th tick.
///
/// Looping voices wrap modulo the table length, interpolating from the last sample
/// back to the first. One-shot voices treat the sample past the end as 0 and are 0
/// once their position reaches the end.
///
/// Positions are held as an integer index plus a fraction in 0...1, so the fraction
/// keeps full precision however long the table. `speed` is per lane, in table samples
/// per tick, and must lie in `0 <= speed < len` (forward playback, at most one wrap per
/// tick). A source: the input is ignored. A one-shot voice at a negative position (a
/// start below 0) holds the first sample until its position reaches 0, and a NaN start
/// or speed gives NaN.
#[derive(Debug, Clone, Copy)]
pub struct TablePlayer<'a, V: GenericVector> {
    table: &'a [V::Element],
    len: V,
    index: V,
    frac: V,
    /// Table samples per tick, per lane.
    pub speed: V,
    looping: bool,
    start: V,
}

#[thermite::no_panic_all]
impl<'a, V: FloatVectorWithBits> TablePlayer<'a, V> {
    /// Voices at `start` (table samples, per lane) moving `speed` samples per tick.
    ///
    /// # Panics
    ///
    /// If `table` is empty, or longer than the element type counts exactly (`2^24`
    /// for `f32`, `2^53` for `f64`).
    #[inline(always)]
    #[may_panic]
    pub fn new(table: &'a [V::Element], start: V, speed: V, looping: bool) -> Self {
        let bits = <V::Element as FloatElementWithBits>::MANTISSA_BITS + 1;
        assert!(!table.is_empty(), "empty table");
        assert!(
            bits >= usize::BITS || table.len() <= 1usize << bits,
            "table longer than the element type counts exactly"
        );
        let len = V::splat(V::Element::from_int(table.len() as thermite::LargeInt));
        let mut player = Self {
            table,
            len,
            index: V::ZERO,
            frac: V::ZERO,
            speed,
            looping,
            start,
        };
        player.restart(V::ZERO.cmp_eq(V::ZERO), start);
        player
    }

    /// Moves the lanes in `m` to position `start` (table samples).
    #[inline(always)]
    pub fn restart(&mut self, m: V::Mask, start: V) {
        let start = if self.looping {
            // A start just below a multiple of the length rounds up to the length itself.
            let wrapped = start - (start / self.len).floor() * self.len;
            wrapped.cmp_ge(self.len).select(V::ZERO, wrapped)
        } else {
            start
        };
        let index = start.floor();
        self.index = m.select(index, self.index);
        self.frac = m.select(start - index, self.frac);
    }

    /// Each lane's current position in table samples.
    #[inline(always)]
    pub fn position(&self) -> V {
        self.index + self.frac
    }

    /// The table.
    #[inline(always)]
    pub fn table(&self) -> &'a [V::Element] {
        self.table
    }
}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits> Node<V> for TablePlayer<'_, V>
where
    <V::Bits as GenericVector>::Element: NumCast,
    V::Bits: VectorIndices<V>,
{
    // The fraction's add, floor and subtract recur, with two gathers per sample.
    const LATENCY: usize = 9;
    const FMA_OPS: usize = 4;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, _: V) -> V {
        let last = self.len - V::ONE;
        let next = self.index + V::ONE;
        let next = if self.looping {
            next.cmp_ge(self.len).select(V::ZERO, next)
        } else {
            next
        };
        // Clamped so a finished one-shot voice still reads in bounds. A negative index
        // reads entry 0 and a NaN one some in-bounds entry: nothing is ever zeroed.
        let (i0, i1) = (self.index.min(last), next.min(last));
        let i0 = i0.cmp_ge(V::ZERO).select(i0, V::ZERO);
        let i1 = i1.cmp_ge(V::ZERO).select(i1, V::ZERO);
        let s0 = V::gather_or_zero(self.table, i0.cast::<V::Bits>());
        let s1 = next
            .cmp_lt(self.len)
            .select(V::gather_or_zero(self.table, i1.cast::<V::Bits>()), V::ZERO);
        let mut out = self.frac.mul_adde(s1 - s0, s0);

        let f = self.frac + self.speed;
        let carry = f.floor();
        self.frac = f - carry;
        let index = self.index + carry;
        if self.looping {
            self.index = index.cmp_ge(self.len).select(index - self.len, index);
        } else {
            out = self.index.cmp_ge(self.len).select(V::ZERO, out);
            self.index = index.min(self.len);
        }
        out
    }

    /// Moves every voice back to the start position given at construction.
    #[inline(always)]
    fn reset(&mut self) {
        self.restart(V::ZERO.cmp_eq(V::ZERO), self.start);
    }
}
