//! Running median and the Hampel outlier filter on one stream.

use alloc::vec;
use alloc::vec::Vec;

use thermite::prelude::*;

/// The median of the last `W` samples of one stream (fewer at the start), kept as a
/// sorted window: each sample is one binary search and one shifted insert and removal,
/// `O(W)` moves but no comparisons beyond `log W`, fast for the windows smoothing uses.
///
/// Policies, decided here because the literature differs: an even count takes the mean
/// of the two middle values (as MATLAB `movmedian`), and a NaN in the window makes the median NaN
/// until it leaves (NaNs are counted, not sorted).
#[derive(Debug, Clone)]
pub struct MovingMedian<E> {
    ring: Vec<E>,
    sorted: Vec<E>,
    pos: usize,
    count: usize,
    nans: usize,
}

#[thermite::no_panic_all]
impl<E: FloatElement> MovingMedian<E> {
    /// A running median over `window` samples.
    ///
    /// # Panics
    ///
    /// If `window` is zero.
    #[may_panic]
    pub fn new(window: usize) -> Self {
        assert!(window > 0, "window must be nonzero");
        Self {
            ring: vec![E::ZERO; window],
            sorted: Vec::with_capacity(window),
            pos: 0,
            count: 0,
            nans: 0,
        }
    }

    /// Adds `x` and returns the median of the window ending with it.
    // Shifts within the sorted `Vec` (`remove`, `insert`), which has panic paths.
    #[may_panic]
    pub fn push(&mut self, x: E) -> E {
        let w = self.ring.len();
        let mut placed = false;
        if self.count == w {
            let old = self.ring[self.pos];
            if is_nan(old) {
                self.nans -= 1;
            } else {
                let i = self.sorted.partition_point(|&v| v < old);
                if is_nan(x) {
                    self.sorted.remove(i);
                } else {
                    // Replace in one shift: `j` counts the values below `x` with `old`
                    // still present, so `x` lands at `j` (left of old's slot) or `j - 1`.
                    let s = &mut self.sorted[..];
                    let j = s.partition_point(|&v| v < x);
                    if j <= i {
                        s.copy_within(j..i, j + 1);
                        s[j] = x;
                    } else {
                        s.copy_within(i + 1..j, i);
                        s[j - 1] = x;
                    }
                    placed = true;
                }
            }
        } else {
            self.count += 1;
        }
        self.ring[self.pos] = x;
        self.pos = if self.pos + 1 == w { 0 } else { self.pos + 1 };
        if is_nan(x) {
            self.nans += 1;
        } else if !placed {
            let i = self.sorted.partition_point(|&v| v < x);
            self.sorted.insert(i, x);
        }
        self.median()
    }

    /// The current window's median.
    pub fn median(&self) -> E {
        if self.nans > 0 || self.sorted.is_empty() {
            return E::ZERO / E::ZERO;
        }
        middle(&self.sorted)
    }

    /// The current window's values in increasing order (NaNs excluded).
    pub fn sorted(&self) -> &[E] {
        &self.sorted
    }
}

#[thermite::no_panic]
fn is_nan<E: FloatElement>(x: E) -> bool {
    x.partial_cmp(&x).is_none()
}

/// The median of sorted `s` (non-empty): the middle value, or the mean of the two.
#[thermite::no_panic]
fn middle<E: FloatElement>(s: &[E]) -> E {
    let n = s.len();
    // NaN for an empty slice, as `median` answers for an empty window.
    let Some(&b) = s.get(n / 2) else {
        return E::ZERO / E::ZERO;
    };
    if n % 2 == 1 {
        return b;
    }
    let Some(&a) = s.get((n / 2).wrapping_sub(1)) else {
        return b;
    };
    let two = E::ONE + E::ONE;
    let sum = a + b;
    // Halve first when the sum overflows.
    if sum - sum == E::ZERO { sum / two } else { a / two + b / two }
}

/// The Hampel filter (F. R. Hampel, "The influence curve and its role in robust
/// estimation", J. Amer. Statist. Assoc. 69(346), 1974): each sample whose distance from
/// the median of the centred window of `2 half + 1` samples exceeds `threshold` scaled
/// median absolute deviations (`$1.4826 \cdot$` MAD, consistent with the standard
/// deviation for Gaussian data) is replaced by that median, as MATLAB's `hampel`. The
/// window is truncated at the ends. Returns the filtered signal and the indices replaced.
pub fn hampel<E: FloatElement>(x: &[E], half: usize, threshold: E) -> (Vec<E>, Vec<usize>) {
    let n = x.len();
    let k = E::from_ratio(14826, 10000);
    let mut y = x.to_vec();
    let mut replaced = Vec::new();
    let mut win: Vec<E> = Vec::with_capacity(2 * half + 1);
    let mut dev: Vec<E> = Vec::with_capacity(2 * half + 1);
    for i in 0..n {
        let (lo, hi) = (i.saturating_sub(half), (i + half + 1).min(n));
        win.clear();
        win.extend(x[lo..hi].iter().copied().filter(|v| !is_nan(*v)));
        if win.is_empty() {
            continue;
        }
        win.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal));
        let med = middle(&win);
        dev.clear();
        dev.extend(win.iter().map(|&v| if v > med { v - med } else { med - v }));
        dev.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal));
        let mad = middle(&dev) * k;
        let d = if x[i] > med { x[i] - med } else { med - x[i] };
        if d > threshold * mad {
            y[i] = med;
            replaced.push(i);
        }
    }
    (y, replaced)
}
