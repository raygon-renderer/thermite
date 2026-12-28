//! Real-time predominant local pulse (PLP) buffer.

use alloc::vec;
use core::cmp::Ordering;
use alloc::vec::Vec;

use thermite::LargeInt;
use thermite::math::RealMath;
use thermite::prelude::*;

use super::{RhythmError, half, int, lane0};

/// The real-time PLP function of Meier, Chiu and Muller (TISMIR 2024, eq. 9), after
/// Grosche and Muller's offline PLP (IEEE TASLP 19(6), 2011): each frame overlap-adds
/// one windowed sinusoid at the frame's tempo and phase,
///
/// ```math
/// \kappa(t) = \frac{w(t)}{\sum_t w(t)} \cos\big(2\pi f t + \arg C\big), \qquad t \in [-N, N],
/// ```
///
/// centered on the newest frame (`$w$` a Hann window of `$2N + 1$` frames, `$C$` the
/// tempogram coefficient at tempo `$f$` cycles per frame). Past kernels fill the
/// future half, so peaks there predict upcoming beats. Consistent kernels add up to
/// values near 1, while kernels at drifting tempi or phases cancel. Half-wave rectification is
/// skipped, as in the real-time paper.
///
/// Index `i` of [`Self::values`] is frame `$n_0 - N + i$`. Frames run in lanes.
pub struct Plp<V: FloatVector> {
    n: usize,
    /// The PLP function, padded with zeros to whole vectors.
    values: Vec<V::Element>,
    /// Normalized Hann window over `t`, zero in the padding.
    window: Vec<V::Element>,
    /// `t = i - N` per index.
    offsets: Vec<V::Element>,
}

// RULE ZERO: per-frame control and construction. The methods below do scalar element
// work (plus one-lane `cos_pi` / `sqrt` at construction and per kernel) and pass `V` to
// the dispatched `add_kernel`.
impl<V: RealMath> Plp<V> {
    /// A PLP buffer of `2 n + 1` frames.
    ///
    /// # Panics
    ///
    /// If `n` is less than 2.
    #[must_use]
    pub fn new(n: usize) -> Self {
        match Self::try_new(n) {
            Ok(plp) => plp,
            Err(e) => panic!("{e}"),
        }
    }

    /// [`Self::new`], reporting an invalid window instead of panicking.
    ///
    /// # Errors
    ///
    /// If `n` is less than 2.
    pub fn try_new(n: usize) -> Result<Self, RhythmError> {
        type E<V> = <V as GenericVector>::Element;
        if n < 2 {
            return Err(RhythmError::PlpWindow);
        }
        let len = 2 * n + 1;
        let padded = len.div_ceil(V::LANES) * V::LANES + V::LANES;
        let mut window = vec![E::<V>::ZERO; padded];
        let mut offsets = vec![E::<V>::ZERO; padded];
        // Hann of 2N + 1 points, zero at both ends, sums to N.
        let norm = E::<V>::ONE / int(n as LargeInt);
        for i in 0..len {
            let t = int::<E<V>>(i as LargeInt) - int(n as LargeInt);
            let c = lane0(V::splat(t / int(n as LargeInt)).cos_pi());
            window[i] = (E::<V>::ONE + c) * half::<E<V>>() * norm;
            offsets[i] = t;
        }
        Ok(Self {
            n,
            values: vec![E::<V>::ZERO; padded],
            window,
            offsets,
        })
    }

    /// `N`, the half window in frames.
    #[inline(always)]
    pub fn half_window(&self) -> usize {
        self.n
    }

    /// The PLP function over frames `$n_0 - N ..= n_0 + N$`.
    #[inline(always)]
    pub fn values(&self) -> &[V::Element] {
        &self.values[..2 * self.n + 1]
    }

    /// Clears the buffer.
    pub fn reset(&mut self) {
        self.values.fill(V::Element::ZERO);
    }

    /// Moves to the next frame: drops the oldest value and opens an empty one at the end.
    pub fn advance(&mut self) {
        let len = 2 * self.n + 1;
        self.values.copy_within(1..len, 0);
        self.values[len - 1] = V::Element::ZERO;
    }

    /// Adds the kernel at `f` cycles per frame with phase from the tempogram coefficient
    /// `(re, im)`, centered on the newest frame, scaled by `weight` (1 for the paper's
    /// unit kernels, while a weight below 1 keeps the PLP within `-1..=1`). A zero
    /// coefficient adds nothing.
    pub fn add_kernel(&mut self, f: V::Element, re: V::Element, im: V::Element, weight: V::Element) {
        let m = lane0(V::splat(re).mul_adde(V::splat(re), V::splat(im * im)).sqrt());
        if m.partial_cmp(&V::Element::ZERO) != Some(Ordering::Greater) {
            return;
        }
        add_kernel::<V>(f, re * weight / m, im * weight / m, &self.offsets, &self.window, &mut self.values);
    }

    /// If index `i` (in `1..2N`) is a local maximum, its value and the parabola-vertex
    /// offset of the peak from `i`, in frames (within half a frame).
    pub fn peak_at(&self, i: usize) -> Option<(V::Element, V::Element)> {
        let v = &self.values;
        let (a, b, c) = (v[i - 1], v[i], v[i + 1]);
        if !(b > a && b >= c) {
            return None;
        }
        Some((b, parabola_vertex(a, b, c)))
    }

    /// The first local maximum after index `i`, as `(index, value, offset)`.
    pub fn next_peak(&self, i: usize) -> Option<(usize, V::Element, V::Element)> {
        (i + 1..2 * self.n).find_map(|k| self.peak_at(k).map(|(v, d)| (k, v, d)))
    }
}

/// Vertex of the parabola through `(-1, a), (0, b), (1, c)`, clamped to half a step.
#[inline(always)]
fn parabola_vertex<E: FloatElement>(a: E, b: E, c: E) -> E {
    let den = a - b - b + c;
    if den.partial_cmp(&E::ZERO) != Some(Ordering::Less) {
        return E::ZERO;
    }
    let d = (a - c) * half::<E>() / den;
    let h = half::<E>();
    if d > h {
        h
    } else if d < -h {
        -h
    } else {
        d
    }
}

/// `values += window * (cos(2 pi f t) c - sin(2 pi f t) s)`, the real part of
/// `z_t = e^{2 pi i f t} (c + i s)`. One `sincos_pi` for the first vector of `t`, then
/// each next vector rotates by `e^{2 pi i f LANES}`.
#[thermite::dispatch(V, outline)]
fn add_kernel<V: RealMath>(
    f: V::Element,
    c: V::Element,
    s: V::Element,
    offsets: &[V::Element],
    window: &[V::Element],
    values: &mut [V::Element],
) {
    let l = V::LANES;
    let n = values.len();
    assert!(
        n.is_multiple_of(l) && offsets.len() == n && window.len() == n,
        "malformed PLP layout"
    );
    let two_f = V::splat(f + f);
    let (sin, cos) = (two_f * V::from_slice(offsets)).sincos_pi();
    let (c, s) = (V::splat(c), V::splat(s));
    let mut zr = cos.mul_adde(c, -(sin * s));
    let mut zi = cos.mul_adde(s, sin * c);
    let (si, sr) = (two_f * V::splat(V::Element::from_int(l as LargeInt))).sincos_pi();
    let (w, v) = (window.as_ptr(), values.as_mut_ptr());
    let mut i = 0;
    while i < n {
        // SAFETY: i + l <= n, the length of both buffers.
        unsafe {
            V::load(w.add(i)).mul_adde(zr, V::load(v.add(i))).store(v.add(i));
        }
        let t = zr.mul_adde(sr, -(zi * si));
        zi = zr.mul_adde(si, zi * sr);
        zr = t;
        i += l;
    }
}
