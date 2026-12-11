//! [`Points`]: a short, fixed-capacity list of points on the line, each marked singular or
//! not. Planner breakpoints and what an adaptive run learns are both kept in one.

/// A point, and whether the integrand is singular there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Point<T> {
    /// Where.
    pub x: T,
    /// Whether the integrand is singular at `x`.
    pub singular: bool,
}

/// Up to `N` points, in the order added, with no allocation.
#[derive(Clone, Copy, Debug)]
pub(super) struct Points<T, const N: usize> {
    items: [Point<T>; N],
    len: usize,
}

impl<T: Copy, const N: usize> Points<T, N> {
    /// None yet. `fill` only initializes the unused slots.
    #[inline(always)]
    pub(super) fn new(fill: T) -> Self {
        Points {
            items: [Point {
                x: fill,
                singular: false,
            }; N],
            len: 0,
        }
    }

    /// The points.
    #[inline(always)]
    pub(super) fn as_slice(&self) -> &[Point<T>] {
        &self.items[..self.len]
    }

    /// Appends `p`, or returns false and changes nothing when full.
    #[inline(always)]
    pub(super) fn push(&mut self, p: Point<T>) -> bool {
        if self.len == N {
            return false;
        }
        self.items[self.len] = p;
        self.len += 1;
        true
    }
}

impl<T: Copy + PartialEq, const N: usize> Points<T, N> {
    /// Adds `x`, or marks the equal point already present singular if `singular` is. False
    /// when `x` is new and there is no room.
    #[inline(always)]
    pub(super) fn merge(&mut self, x: T, singular: bool) -> bool {
        let mut i = 0;
        while i < self.len {
            if self.items[i].x == x {
                self.items[i].singular |= singular;
                return true;
            }
            i += 1;
        }
        self.push(Point { x, singular })
    }
}

impl<T: Copy + PartialOrd, const N: usize> Points<T, N> {
    /// The points strictly between `lo` and `hi`, ordered from `lo` to `hi` (either way
    /// round), equal ones merged.
    #[inline(always)]
    pub(super) fn sorted_between(&self, lo: T, hi: T) -> Self {
        // Descending only when hi < lo, and equal or unordered ends keep ascending order.
        let ascending = hi >= lo || lo.partial_cmp(&hi).is_none();
        let before = |x: T, y: T| if ascending { x < y } else { y < x };
        let mut out = Points::new(lo);
        let mut i = 0;
        while i < self.len {
            let p = self.items[i];
            i += 1;
            if !(before(lo, p.x) && before(p.x, hi)) {
                continue;
            }
            let mut j = 0;
            while j < out.len && before(out.items[j].x, p.x) {
                j += 1;
            }
            if j < out.len && !before(p.x, out.items[j].x) {
                out.items[j].singular |= p.singular;
                continue;
            }
            let mut k = out.len;
            while k > j {
                out.items[k] = out.items[k - 1];
                k -= 1;
            }
            out.items[j] = p;
            out.len += 1;
        }
        out
    }
}
