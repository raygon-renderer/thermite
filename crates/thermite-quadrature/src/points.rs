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

#[thermite::no_panic_all]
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
        // `len <= N` always; the clamp never binds.
        &self.items[..self.len.min(N)]
    }

    /// Appends `p`, or returns false and changes nothing when full.
    #[inline(always)]
    pub(super) fn push(&mut self, p: Point<T>) -> bool {
        match self.items.get_mut(self.len) {
            Some(slot) => {
                *slot = p;
                self.len += 1;
                true
            }
            None => false,
        }
    }
}

#[thermite::no_panic_all]
impl<T: Copy + PartialEq, const N: usize> Points<T, N> {
    /// Adds `x`, or marks the equal point already present singular if `singular` is. False
    /// when `x` is new and there is no room.
    #[inline(always)]
    pub(super) fn merge(&mut self, x: T, singular: bool) -> bool {
        for item in self.items.iter_mut().take(self.len) {
            if item.x == x {
                item.singular |= singular;
                return true;
            }
        }
        self.push(Point { x, singular })
    }
}

#[thermite::no_panic_all]
impl<T: Copy + PartialOrd, const N: usize> Points<T, N> {
    /// The points strictly between `lo` and `hi`, ordered from `lo` to `hi` (either way
    /// round), equal ones merged.
    // Runs the element type's own comparisons.
    #[inline(always)]
    #[may_panic]
    pub(super) fn sorted_between(&self, lo: T, hi: T) -> Self {
        // Descending only when hi < lo, and equal or unordered ends keep ascending order.
        let ascending = hi >= lo || lo.partial_cmp(&hi).is_none();
        let before = |x: T, y: T| if ascending { x < y } else { y < x };
        let mut out = Points::new(lo);
        for &p in self.as_slice() {
            if !(before(lo, p.x) && before(p.x, hi)) {
                continue;
            }
            // `out` holds fewer than `N` points here: at most one per point before `p`.
            let len = out.len.min(N);
            let live = &mut out.items[..len];
            let mut j = 0;
            while j < live.len() && before(live[j].x, p.x) {
                j += 1;
            }
            if let Some(q) = live.get_mut(j)
                && !before(p.x, q.x)
            {
                q.singular |= p.singular;
                continue;
            }
            // Shift `j..len` up one and put `p` at `j`.
            if let Some(w) = out.items.get_mut(j..=len) {
                let mut k = w.len();
                while k > 1 {
                    k -= 1;
                    w[k] = w[k - 1];
                }
                if let Some(first) = w.first_mut() {
                    *first = p;
                    out.len += 1;
                }
            }
        }
        out
    }
}
