//! Whole-signal utilities with the semantics of `scipy.signal` and numpy: peak finding
//! with prominence and width, detrending, phase unwrapping.

use alloc::vec::Vec;

use thermite::prelude::*;

/// Bounds on a peak property: `min ..= max`, either open.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Range<E> {
    /// Lower bound (inclusive).
    pub min: Option<E>,
    /// Upper bound (inclusive).
    pub max: Option<E>,
}

#[thermite::no_panic_all]
impl<E: PartialOrd + Copy> Range<E> {
    /// At least `min`.
    pub fn at_least(min: E) -> Self {
        Self { min: Some(min), max: None }
    }

    /// Between `min` and `max`.
    pub fn between(min: E, max: E) -> Self {
        Self {
            min: Some(min),
            max: Some(max),
        }
    }

    fn holds(&self, v: E) -> bool {
        self.min.is_none_or(|m| v >= m) && self.max.is_none_or(|m| v <= m)
    }
}

/// What [`find_peaks`] keeps (scipy's `find_peaks` arguments, `None` disables a test).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PeakSpec<E> {
    /// Peak height.
    pub height: Option<Range<E>>,
    /// Vertical distance to both neighbouring samples (scipy's `threshold`).
    pub threshold: Option<Range<E>>,
    /// Minimum horizontal distance between kept peaks (samples, at least 1): lower peaks
    /// within it of a higher one are removed, the higher first. Equal heights keep the
    /// earlier peak (scipy's order is unspecified there).
    pub distance: Option<usize>,
    /// Prominence.
    pub prominence: Option<Range<E>>,
    /// Width at `rel_height` of the prominence (samples).
    pub width: Option<Range<E>>,
    /// Window for the prominence's bases (samples around the peak, or `None` for the
    /// whole signal).
    pub wlen: Option<usize>,
    /// Where the width is measured, as a fraction of the prominence below the peak
    /// (scipy's default 0.5).
    pub rel_height: E,
    /// Number of samples in a flat peak.
    pub plateau_size: Option<Range<usize>>,
}

#[thermite::no_panic_all]
impl<E: FloatElement> Default for PeakSpec<E> {
    fn default() -> Self {
        Self {
            height: None,
            threshold: None,
            distance: None,
            prominence: None,
            width: None,
            wlen: None,
            rel_height: E::FRAC_1_2,
            plateau_size: None,
        }
    }
}

/// A peak and its properties. The ones its spec asked for are always filled, and
/// prominence and width are computed for every kept peak.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Peak<E> {
    /// Index of the peak (the middle of a plateau, rounding down).
    pub index: usize,
    /// First and last index of its plateau.
    pub plateau: (usize, usize),
    /// Prominence: height above the higher of the two bases.
    pub prominence: E,
    /// The lowest points between the peak and a higher sample (or the window's edge) on
    /// each side.
    pub bases: (usize, usize),
    /// Width at `rel_height` (samples, interpolated).
    pub width: E,
    /// The height the width is measured at.
    pub width_height: E,
    /// Interpolated left and right crossing positions of that height.
    pub crossings: (E, E),
}

/// Local maxima of `x` by the rules of `scipy.signal.find_peaks`: a sample higher than
/// both neighbours, or a flat run higher than the samples on both sides (its middle, rounding down, is the peak). The end samples
/// are never peaks. Then the filters of `spec` in scipy's order: plateau size, height,
/// threshold, distance, prominence, width.
pub fn find_peaks<E: FloatElement>(x: &[E], spec: &PeakSpec<E>) -> Vec<Peak<E>> {
    let n = x.len();
    let mut peaks: Vec<Peak<E>> = Vec::new();
    let mut i = 1;
    while n >= 3 && i < n - 1 {
        if x[i - 1] < x[i] {
            // Ahead past a plateau.
            let mut j = i + 1;
            while j < n - 1 && x[j] == x[i] {
                j += 1;
            }
            if x[j] < x[i] {
                let (l, r) = (i, j - 1);
                peaks.push(Peak {
                    index: (l + r) / 2,
                    plateau: (l, r),
                    prominence: E::ZERO,
                    bases: (0, 0),
                    width: E::ZERO,
                    width_height: E::ZERO,
                    crossings: (E::ZERO, E::ZERO),
                });
                i = j;
                continue;
            }
        }
        i += 1;
    }
    if let Some(r) = spec.plateau_size {
        peaks.retain(|p| r.holds(p.plateau.1 - p.plateau.0 + 1));
    }
    if let Some(r) = spec.height {
        peaks.retain(|p| r.holds(x[p.index]));
    }
    if let Some(r) = spec.threshold {
        peaks.retain(|p| {
            let i = p.index;
            let (left, right) = (x[i] - x[i - 1], x[i] - x[i + 1]);
            let lo = if left < right { left } else { right };
            let hi = if left < right { right } else { left };
            r.min.is_none_or(|m| lo >= m) && r.max.is_none_or(|m| hi <= m)
        });
    }
    if let Some(d) = spec.distance {
        let d = d.max(1);
        // Highest first, and earlier first among equal heights.
        let mut order: Vec<usize> = (0..peaks.len()).collect();
        order.sort_by(|&a, &b| {
            x[peaks[b].index]
                .partial_cmp(&x[peaks[a].index])
                .unwrap_or(core::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        let mut keep = alloc::vec![true; peaks.len()];
        for &a in &order {
            if !keep[a] {
                continue;
            }
            let ia = peaks[a].index;
            // Neighbours on each side within d - 1 samples.
            let mut b = a;
            while b > 0 && ia - peaks[b - 1].index < d {
                b -= 1;
                keep[b] = false;
            }
            let mut b = a + 1;
            while b < peaks.len() && peaks[b].index - ia < d {
                keep[b] = false;
                b += 1;
            }
        }
        let mut k = 0;
        peaks.retain(|_| {
            k += 1;
            keep[k - 1]
        });
    }
    for p in &mut peaks {
        prominence(x, p, spec.wlen);
        width(x, p, spec.rel_height);
    }
    if let Some(r) = spec.prominence {
        peaks.retain(|p| r.holds(p.prominence));
    }
    if let Some(r) = spec.width {
        peaks.retain(|p| r.holds(p.width));
    }
    peaks
}

/// Prominence, as scipy's `_peak_prominences`: within the window, walk out from the peak
/// on each side until a strictly higher sample, taking the lowest point passed as that
/// side's base.
fn prominence<E: FloatElement>(x: &[E], p: &mut Peak<E>, wlen: Option<usize>) {
    let n = x.len();
    let i = p.index;
    let (lo, hi) = match wlen {
        // As in scipy: wlen rounded up to odd, half on each side.
        Some(w) if w > 1 => {
            let half = w / 2;
            (i.saturating_sub(half), (i + half).min(n - 1))
        }
        _ => (0, n - 1),
    };
    let h = x[i];
    let (mut left_min, mut lb) = (h, i);
    let mut j = i;
    while j > lo && x[j - 1] <= h {
        j -= 1;
        if x[j] < left_min {
            left_min = x[j];
            lb = j;
        }
    }
    let (mut right_min, mut rb) = (h, i);
    let mut j = i;
    while j < hi && x[j + 1] <= h {
        j += 1;
        if x[j] < right_min {
            right_min = x[j];
            rb = j;
        }
    }
    p.bases = (lb, rb);
    p.prominence = h - if left_min > right_min { left_min } else { right_min };
}

/// Width, as scipy's `_peak_widths`: the height `peak - prominence rel_height`, and where
/// the signal first falls below it on each side (bounded by the bases), linearly
/// interpolated.
fn width<E: FloatElement>(x: &[E], p: &mut Peak<E>, rel_height: E) {
    let i = p.index;
    let h = x[i] - p.prominence * rel_height;
    let (lb, rb) = p.bases;
    let mut j = i;
    while lb < j && h < x[j] {
        j -= 1;
    }
    let mut left = E::from_int(j as thermite::LargeInt);
    if x[j] < h {
        left = left + (h - x[j]) / (x[j + 1] - x[j]);
    }
    let mut j = i;
    while j < rb && h < x[j] {
        j += 1;
    }
    let mut right = E::from_int(j as thermite::LargeInt);
    if x[j] < h {
        right = right - (h - x[j]) / (x[j - 1] - x[j]);
    }
    p.width_height = h;
    p.crossings = (left, right);
    p.width = right - left;
}

/// Neumaier-compensated sum.
fn neumaier<E: FloatElement>(it: impl Iterator<Item = E>) -> E {
    let (mut s, mut c) = (E::ZERO, E::ZERO);
    for v in it {
        let (hi, lo) = crate::policy::two_sum_e(s, v);
        s = hi;
        c = c + lo;
    }
    s + c
}

/// Removes the mean (`linear = false`) or the least-squares line (`linear = true`) from
/// `x` in place, as `scipy.signal.detrend`.
#[thermite::no_panic]
pub fn detrend<E: FloatElement>(x: &mut [E], linear: bool) {
    let n = x.len();
    if n == 0 {
        return;
    }
    let ne = E::from_int(n as thermite::LargeInt);
    let mean = neumaier(x.iter().copied()) / ne;
    if !linear {
        for v in x.iter_mut() {
            *v = *v - mean;
        }
        return;
    }
    let c = E::from_int((n - 1) as thermite::LargeInt) / (E::ONE + E::ONE);
    let stx = neumaier(x.iter().enumerate().map(|(t, &v)| (E::from_int(t as thermite::LargeInt) - c) * (v - mean)));
    let stt = neumaier((0..n).map(|t| {
        let tc = E::from_int(t as thermite::LargeInt) - c;
        tc * tc
    }));
    let slope = if stt > E::ZERO { stx / stt } else { E::ZERO };
    for (t, v) in x.iter_mut().enumerate() {
        let tc = E::from_int(t as thermite::LargeInt) - c;
        *v = *v - slope.mul_add(tc, mean);
    }
}

/// Unwraps a phase sequence in place, as `numpy.unwrap(p, discont, period)`. Wherever a
/// step is at least `discont` (and at least half the period) in size, whole periods are
/// added or removed so the step lies within half a period, and the correction carries to
/// every later sample. A step of exactly half a period keeps its sign.
#[thermite::no_panic]
pub fn unwrap<E: FloatElement>(p: &mut [E], discont: E, period: E) {
    let half = period / (E::ONE + E::ONE);
    let discont = if discont < half { half } else { discont };
    let mut correction = E::ZERO;
    let mut prev = match p.first() {
        Some(&v) => v,
        None => return,
    };
    for v in p.iter_mut().skip(1) {
        let d = *v - prev;
        prev = *v;
        // mod(d + half, period) - half, floored.
        let shifted = d + half;
        let mut m = shifted - E::floor(shifted / period) * period;
        if m < E::ZERO {
            m = m + period;
        }
        let mut dm = m - half;
        if dm == -half && d > E::ZERO {
            dm = half;
        }
        let abs = if d < E::ZERO { -d } else { d };
        if abs >= discont {
            correction = correction + (dm - d);
        }
        *v = *v + correction;
    }
}

/// The sawtooth wave at `phase` (cycles, per lane), as `scipy.signal.sawtooth` at
/// `2 pi phase`, rising linearly from -1 to 1 over the first `width` of each cycle and
/// falling back over the rest (`width = 1`: a rising ramp, `1/2`: a triangle, `0`:
/// falling).
#[inline(always)]
#[thermite::no_panic]
pub fn sawtooth<V: FloatVector>(phase: V, width: V) -> V {
    let p = phase - phase.floor();
    // phase - floor(phase) can round up to 1, so keep the left limit just below it.
    let p = p.min(V::ONE - V::HALF * V::splat(<V::Element as thermite::math::FloatConsts>::EPSILON));
    let rising = p.mul_adde(V::TWO, -width) / width;
    let falling = (width - p).mul_adde(V::TWO, V::ONE - width) / (V::ONE - width);
    p.cmp_lt(width).select(rising, falling)
}

/// The square wave at `phase` (cycles, per lane), as `scipy.signal.square` at
/// `2 pi phase`: 1 for the first `duty` of each cycle, -1 for the rest.
#[inline(always)]
#[thermite::no_panic]
pub fn square<V: FloatVector>(phase: V, duty: V) -> V {
    let p = phase - phase.floor();
    // phase - floor(phase) can round up to 1, so keep the left limit just below it.
    let p = p.min(V::ONE - V::HALF * V::splat(<V::Element as thermite::math::FloatConsts>::EPSILON));
    p.cmp_lt(duty).select(V::ONE, -V::ONE)
}

/// The Gaussian-modulated sinusoid at time `t` (s, per lane), as `scipy.signal.gausspulse`:
/// `$e^{-a t^2} \cos(2\pi f_c t)$` with `$a = -(\pi f_c b)^2 / (4 \ln r)$`, `b` the
/// fractional bandwidth measured where the spectrum falls to `r` (`bwr` dB, negative). scipy's defaults are `b = 0.5` and -6 dB.
#[inline(always)]
#[thermite::no_panic]
pub fn gausspulse<V: thermite::math::TranscendentalMath>(t: V, fc: V, bw: V, bwr: V) -> V {
    // ln(10^(bwr / 20)) = bwr ln(10) / 20.
    let ln_ref = bwr * V::LN_10 / V::splat(<V::Element as FloatElement>::from_int(20));
    let pfb = V::PI * fc * bw;
    let a = -(pfb * pfb) / (V::splat(<V::Element as FloatElement>::from_int(4)) * ln_ref);
    (-(a * t * t)).exp() * (V::TWO * fc * t).cos_pi()
}
