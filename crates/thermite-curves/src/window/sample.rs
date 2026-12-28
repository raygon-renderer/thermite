//! Windows sampled into buffers: a dense fill over a discrete span, and the weight tables of a
//! resampling filter (precomputed once per source and destination size, as image resizers do).

use thermite::math::policy::Policy;
use thermite::vector::CastVector;
use thermite::prelude::*;

use super::{Profile, Window, WindowQuadrature};
use crate::CurveVector;

/// `out[i]` = the window at sample index `i`, for a window on a discrete span of `out.len()`
/// samples (or at centred offsets `0, 1, ...` on a continuous one).
#[thermite::dispatch(V, outline)]
pub fn fill<V: CurveVector, P: Policy, W: Window<V::Element> + Profile<V, V::Element>>(window: &W, out: &mut [V::Element]) {
    let n = out.len();
    let mut j = 0;
    while j < n {
        let t = V::splat(int(j)) + V::indexed();
        window.eval::<P, V>(t).copy_to_slice_partial(&mut out[j..]);
        j += V::LANES;
    }
}

/// How a resampling filter turns the kernel into a weight per source pixel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Weights {
    /// The kernel at the pixel centre.
    Point,
    /// The kernel averaged over the pixel ([`Window::cell_average`]): exact for box (area)
    /// filtering, and smoother than point samples under strong minification.
    Area,
}

impl Weights {
    /// How far a pixel's own extent reaches past its centre, in source pixels: a pixel under
    /// [`Area`](Self::Area) overlaps the kernel up to half a pixel outside its support.
    #[inline(always)]
    #[thermite::no_panic]
    fn pad<E: FloatElement>(self) -> E {
        match self {
            Self::Point => E::ZERO,
            Self::Area => E::from_ratio(1, 2),
        }
    }
}

/// What a resampling filter does with weight that falls outside the source. The names follow
/// OpenCV's border modes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Edge {
    /// Onto the edge pixel, as if the edge pixel repeated (`aaa|abcd|ddd`, stb_image_resize's
    /// default).
    Clamp,
    /// Dropped, and the remaining weights renormalized (Pillow).
    Renormalize,
    /// Onto the mirror image across the edge, the edge pixel repeated (`cba|abcd|dcb`).
    Reflect,
    /// Onto the mirror image about the edge pixel, which is not repeated (`dcb|abcd|cba`).
    Reflect101,
    /// Periodic (`bcd|abcd|abc`). The source is read padded by [`margin`](Resample::margin)
    /// wrapped pixels on each side, and the starts index that padded source.
    Wrap,
}

/// How a filter bank's weights are laid out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// `weights[k * dst + j]`: one row per tap across the outputs, so a vector of consecutive
    /// outputs loads one weight vector per tap (the SIMD horizontal pass).
    TapMajor,
    /// `weights[j * taps + k]`: each output's taps together, for a dot product per output.
    RowMajor,
}

/// The geometry of a resampling filter from `src` to `dst` pixels along one axis, for a kernel
/// window on a continuous span of half-width `R`.
///
/// Pixel `i` has its centre at `i`, and output pixel `j` maps to source position
/// `$c_j = (j + \tfrac12)\, s - \tfrac12$`, `$s = \mathrm{src}/\mathrm{dst}$`. When minifying
/// (`s > 1`) the kernel is stretched by `s`, so it low-passes before decimating. It is never
/// shrunk when magnifying. Each output pixel reads [`taps`](Self::taps) consecutive source
/// pixels from its start index, every start within `[0, src - taps]` (within the padded source
/// for [`Edge::Wrap`]).
///
/// [`warp`](Self::warp) is the same filter for a mapping with its own centre and scale per
/// output pixel ([`resample_weights_warp`]).
#[derive(Clone, Copy, Debug)]
pub struct Resample<E> {
    src: u32,
    dst: u32,
    taps: u32,
    /// Pixels the widest stretched support can touch, before limiting to the source.
    reach: u32,
    half_width: E,
    scale: E,
    /// The uniform resize's stretch, or the largest a warp may use.
    stretch: E,
    weights: Weights,
    edge: Edge,
    layout: Layout,
}

#[thermite::no_panic_all]
impl<E: FloatElement> Resample<E> {
    /// `half_width` is the kernel window's (its span's [`half_width`](super::Span::half_width)).
    /// Tap-major (see [`with_layout`](Self::with_layout)). The geometry is formed in `V`.
    ///
    /// # Panics
    ///
    /// If `src` or `dst` is zero.
    #[inline(always)]
    #[may_panic]
    pub fn new<V: CurveVector<Element = E>>(half_width: E, src: u32, dst: u32, weights: Weights, edge: Edge) -> Self {
        assert!(src > 0 && dst > 0, "resampling needs pixels on both sides");
        let scale = int::<E>(src as usize) / int(dst as usize);
        Self::with_stretch::<V>(half_width, src, dst, scale, scale, weights, edge)
    }

    /// A warp's filter: output `j` reads around its own centre with its own scale (source
    /// pixels per output pixel), each at most `max_scale`, which sizes [`taps`](Self::taps).
    ///
    /// # Panics
    ///
    /// If `src` or `dst` is zero.
    #[inline(always)]
    #[may_panic]
    pub fn warp<V: CurveVector<Element = E>>(half_width: E, src: u32, dst: u32, max_scale: E, weights: Weights, edge: Edge) -> Self {
        assert!(src > 0 && dst > 0, "resampling needs pixels on both sides");
        let scale = int::<E>(src as usize) / int(dst as usize);
        Self::with_stretch::<V>(half_width, src, dst, scale, max_scale, weights, edge)
    }

    #[inline(always)]
    #[may_panic]
    fn with_stretch<V: CurveVector<Element = E>>(
        half_width: E,
        src: u32,
        dst: u32,
        scale: E,
        widest: E,
        weights: Weights,
        edge: Edge,
    ) -> Self {
        let stretch = if widest > E::ONE { widest } else { E::ONE };
        let support = half_width * stretch + weights.pad::<E>();
        // Pixels within `support` of a centre: at most `ceil(2 support) + 1`.
        let width = V::splat(support + support).ceil().max(V::ONE);
        let n: usize = width.cast::<V::Unsigned>().extract::<0>().try_into().ok().expect("filter support too wide");
        let n = u32::try_from(n).expect("filter support too wide");
        let reach = n.checked_add(1).expect("filter support too wide");
        Self {
            src,
            dst,
            taps: if edge == Edge::Wrap { reach } else { reach.min(src) },
            reach,
            half_width,
            scale,
            stretch,
            weights,
            edge,
            layout: Layout::TapMajor,
        }
    }

    /// This filter with its weights in `layout`.
    pub fn with_layout(mut self, layout: Layout) -> Self {
        self.layout = layout;
        self
    }

    /// Weights in the bank, `taps * dst`, saturated to `usize::MAX` (which no slice holds).
    #[inline(always)]
    fn bank_len(&self) -> usize {
        self.taps().saturating_mul(self.dst())
    }

    /// Source pixels read per output pixel.
    pub fn taps(&self) -> usize {
        self.taps as usize
    }

    pub fn src(&self) -> usize {
        self.src as usize
    }

    pub fn dst(&self) -> usize {
        self.dst as usize
    }

    pub fn layout(&self) -> Layout {
        self.layout
    }

    /// Wrapped pixels the source needs on each side for [`Edge::Wrap`] (zero otherwise): pixel
    /// `p` of the padded source is source pixel `(p - margin) mod src`.
    pub fn margin(&self) -> usize {
        if self.edge == Edge::Wrap { self.taps as usize } else { 0 }
    }
}

/// `n` as a float.
#[inline(always)]
#[thermite::no_panic]
fn int<E: FloatElement>(n: usize) -> E {
    E::from_int(n as thermite::LargeInt)
}

/// The weight of source pixel `i` (a float index per lane) for outputs centred at `c`, the
/// kernel stretched by `1 / inv`.
#[inline(always)]
fn tap_weight<V: CurveVector + WindowQuadrature, P: Policy, W: Window<V::Element> + Profile<V, V::Element>>(
    r: &Resample<V::Element>,
    window: &W,
    i: V,
    c: V,
    inv: V,
) -> V {
    let t = (i - c) * inv;
    match r.weights {
        Weights::Point => window.eval::<P, V>(t),
        Weights::Area => window.cell_average::<P, V, V, V>(t, inv),
    }
}

/// Tap `k` of outputs `j..j + lanes` (the rest zero).
// Indexes the caller's buffer, checked.
#[inline(always)]
fn load_tap<E, V: GenericVector>(r: &Resample<E>, weights: &[V::Element], j: usize, k: usize, lanes: usize) -> V {
    let (dst, taps) = (r.dst as usize, r.taps as usize);
    match r.layout {
        Layout::TapMajor => V::from_slice_or(&weights[k * dst + j..(k + 1) * dst], <V::Element as Element>::ZERO),
        Layout::RowMajor => {
            let mut w = V::EMPTY;
            let mut l = 0;
            while l < lanes {
                w = w.insertv(l, weights[(j + l) * taps + k]);
                l += 1;
            }
            w
        }
    }
}

/// Stores tap `k` of outputs `j..j + lanes`.
// Indexes the caller's buffer, checked.
#[inline(always)]
fn store_tap<E, V: GenericVector>(r: &Resample<E>, weights: &mut [V::Element], j: usize, k: usize, lanes: usize, w: V) {
    let (dst, taps) = (r.dst as usize, r.taps as usize);
    match r.layout {
        Layout::TapMajor => w.copy_to_slice_partial(&mut weights[k * dst + j..(k + 1) * dst]),
        Layout::RowMajor => {
            let mut l = 0;
            while l < lanes {
                weights[(j + l) * taps + k] = w.extractv(l);
                l += 1;
            }
        }
    }
}

/// The source pixel that out-of-range pixel `i` stands for under `edge` (only lanes outside
/// `[0, src)` are read).
#[inline(always)]
#[thermite::no_panic]
fn edge_pixel<V: CurveVector>(edge: Edge, i: V, src: usize) -> V {
    let n = V::splat(int(src));
    match edge {
        Edge::Reflect => {
            let p = n + n;
            let q = i - p * (i / p).floor();
            q.cmp_ge(n).select(p - V::ONE - q, q)
        }
        Edge::Reflect101 if src > 1 => {
            let p = (n - V::ONE) + (n - V::ONE);
            let q = i - p * (i / p).floor();
            q.cmp_ge(n).select(p - q, q)
        }
        Edge::Reflect101 => V::ZERO,
        _ => i.max(V::ZERO).min(n - V::ONE),
    }
}

/// The weights of outputs `j..` (one vector of them), centred at `c` with stretch `stretch`.
#[inline(always)]
fn bank_chunk<V, P: Policy, W>(
    r: &Resample<V::Element>,
    window: &W,
    j: usize,
    c: V,
    stretch: V,
    starts: &mut [<V::Element as Element>::Unsigned],
    weights: &mut [V::Element],
) where
    V: CurveVector + WindowQuadrature,
    W: Window<V::Element> + Profile<V, V::Element>,
{
    let (src, taps) = (r.src as usize, r.taps as usize);
    let lanes = (r.dst as usize - j).min(V::LANES);
    let inv = V::ONE / stretch;
    let first = (c - V::splat(r.half_width) * stretch - V::splat(r.weights.pad())).ceil();
    // The first pixel each output keeps: the support's first pixel, moved into the source
    // (into the padded source, unmoved, for `Wrap`).
    let (lo, start) = if r.edge == Edge::Wrap {
        (first, first + V::splat(int(taps)))
    } else {
        let s = first.max(V::ZERO).min(V::splat(int(src - taps)));
        (s, s)
    };
    start.cast::<V::Unsigned>().copy_to_slice_partial(&mut starts[j..r.dst as usize]);

    let mut sum = V::ZERO;
    let mut k = 0;
    while k < taps {
        let w = tap_weight::<V, P, W>(r, window, lo + V::splat(int(k)), c, inv);
        sum += w;
        store_tap(r, weights, j, k, lanes, w);
        k += 1;
    }

    // Weight beyond the source onto the pixels it stands for, all within the kept taps:
    // below 0 only where `lo` was moved up to 0, above only where `lo = src - taps`, and the
    // mirror images of a support narrower than the source land inside its own window.
    if matches!(r.edge, Edge::Clamp | Edge::Reflect | Edge::Reflect101) {
        let n = V::splat(int(src));
        let mut k = 0;
        while k < r.reach as usize {
            let i = first + V::splat(int(k));
            let out = i.cmp_lt(V::ZERO) | i.cmp_ge(n);
            if out.any() {
                let w = out.select(tap_weight::<V, P, W>(r, window, i, c, inv), V::ZERO);
                sum += w;
                let target = edge_pixel(r.edge, i, src) - lo;
                let mut t = 0;
                while t < taps {
                    let add = target.cmp_eq(V::splat(int(t))).select(w, V::ZERO);
                    store_tap(r, weights, j, t, lanes, load_tap::<_, V>(r, weights, j, t, lanes) + add);
                    t += 1;
                }
            }
            k += 1;
        }
    }

    let mut k = 0;
    while k < taps {
        let w = load_tap::<_, V>(r, weights, j, k, lanes);
        store_tap(r, weights, j, k, lanes, w / sum);
        k += 1;
    }
}

/// The weight tables of `r` for `window`: the weight of source pixel `starts[j] + k` in output
/// pixel `j`, in `r`'s [`Layout`]. Every output's weights sum to 1, up to rounding.
///
/// The kernel must reach at least one source pixel of every output: a point-sampled kernel
/// narrower than the pixel spacing (a box of half-width `$\tfrac12$` when magnifying) can miss
/// them all, and that output's weights are then NaN.
///
/// # Panics
///
/// If `starts` is shorter than `dst` or `weights` than `taps * dst`.
#[thermite::dispatch(V, outline)]
pub fn resample_weights<V, P: Policy, W>(
    r: &Resample<V::Element>,
    window: &W,
    starts: &mut [<V::Element as Element>::Unsigned],
    weights: &mut [V::Element],
) where
    V: CurveVector + WindowQuadrature,
    W: Window<V::Element> + Profile<V, V::Element>,
{
    let dst = r.dst as usize;
    assert!(starts.len() >= dst && weights.len() >= r.bank_len(), "buffers too short for the filter");
    let (scale, stretch) = (V::splat(r.scale), V::splat(r.stretch));
    let mut j = 0;
    while j < dst {
        let jv = V::splat(int(j)) + V::indexed();
        // Plain multiply and add: the start must be the same on every backend.
        let c = (jv + V::HALF) * scale - V::HALF;
        bank_chunk::<V, P, W>(r, window, j, c, stretch, starts, weights);
        j += V::LANES;
    }
}

/// As [`resample_weights`], for a warp: output `j` centres at source position `centres[j]`
/// (within `$[-\tfrac12, \mathrm{src} - \tfrac12]$`) with `scales[j]` source pixels per output
/// pixel there (the mapping's local derivative), so the kernel is stretched by
/// `max(scales[j], 1)` per output. Scales above the filter's `max_scale` are truncated to its
/// taps.
///
/// # Panics
///
/// If `centres` or `scales` is shorter than `dst`, or the buffers as for [`resample_weights`].
#[thermite::dispatch(V, outline)]
pub fn resample_weights_warp<V, P: Policy, W>(
    r: &Resample<V::Element>,
    window: &W,
    centres: &[V::Element],
    scales: &[V::Element],
    starts: &mut [<V::Element as Element>::Unsigned],
    weights: &mut [V::Element],
) where
    V: CurveVector + WindowQuadrature,
    W: Window<V::Element> + Profile<V, V::Element>,
{
    let dst = r.dst as usize;
    assert!(centres.len() >= dst && scales.len() >= dst, "a centre and a scale per output");
    assert!(starts.len() >= dst && weights.len() >= r.bank_len(), "buffers too short for the filter");
    let widest = V::splat(r.stretch);
    let mut j = 0;
    while j < dst {
        let c = V::from_slice_or(&centres[j..dst], V::Element::ZERO);
        let s = V::from_slice_or(&scales[j..dst], V::Element::ONE);
        bank_chunk::<V, P, W>(r, window, j, c, s.max(V::ONE).min(widest), starts, weights);
        j += V::LANES;
    }
}

/// `weights` (a bank of `r`, in its layout) as fixed point with `frac` fraction bits in
/// `out`, each weight rounded to the nearest multiple of `$2^{-\mathrm{frac}}$` and each output's
/// largest weight then corrected so the output sums to exactly `$2^{\mathrm{frac}}$`: a flat
/// input stays flat (Pillow's 8-bit resampler, generically).
///
/// `W` is the fixed-point vector: integers with `V`'s lanes, cast from `V` (`i16` lanes for 8-bit
/// images at `frac = 14`, `i32` for 16-bit). Values that do not fit `W`'s element follow
/// thermite's float-to-int cast.
///
/// # Panics
///
/// If the buffers are shorter than the bank.
#[thermite::dispatch(V, outline)]
pub fn quantize_weights<V: CurveVector, W>(r: &Resample<V::Element>, weights: &[V::Element], frac: u32, out: &mut [W::Element])
where
    W: NumericVector + CastVector<V> + GenericVector<Lanes = V::Lanes>,
    V: CastVector<W>,
{
    let (dst, taps) = (r.dst as usize, r.taps as usize);
    let bank = r.bank_len();
    assert!(weights.len() >= bank && out.len() >= bank, "buffers too short for the filter");
    let scale = V::splat(int(1usize << frac));
    let one: W = scale.cast();
    let mut j = 0;
    while j < dst {
        let lanes = (dst - j).min(V::LANES);
        // Rounded weights, their sum in `W`, and the tap of each output's largest weight.
        let (mut sum, mut big, mut big_k) = (W::ZERO, V::ZERO, V::ZERO);
        let mut k = 0;
        while k < taps {
            let w: V = load_tap(r, weights, j, k, lanes);
            sum = sum + (w * scale).round().cast::<W>();
            let a = w.abs();
            let more = a.cmp_gt(big);
            big = more.select(a, big);
            big_k = more.select(V::splat(int(k)), big_k);
            k += 1;
        }
        // The shortfall goes onto the largest weight, so each output sums to exactly `one`.
        let fix: V = (one - sum).cast();
        let mut k = 0;
        while k < taps {
            let w: V = load_tap(r, weights, j, k, lanes);
            let q = (w * scale).round() + big_k.cmp_eq(V::splat(int(k))).select(fix, V::ZERO);
            store_tap(r, out, j, k, lanes, q.cast::<W>());
            k += 1;
        }
        j += V::LANES;
    }
}

/// `out[y * width + x]` = the window's radial form at pixel `(x, y)`, its distance from the
/// image centre `$((w - 1)/2, (h - 1)/2)$` measured in steps of `step` kernel units per pixel:
/// a 2D radial kernel ([`Window::eval_radial`]) sampled for convolution.
///
/// # Panics
///
/// If `out` is shorter than `width * height`.
#[thermite::dispatch(V, outline)]
pub fn fill_radial<V: CurveVector, P: Policy, W: Window<V::Element> + Profile<V, V::Element>>(
    window: &W,
    width: usize,
    height: usize,
    step: V::Element,
    out: &mut [V::Element],
) {
    assert!(out.len() >= width.saturating_mul(height), "buffer too short for the image");
    let s = V::splat(step);
    let (cx, cy) = (V::splat(int(width.saturating_sub(1))) * V::HALF, V::splat(int(height.saturating_sub(1))) * V::HALF);
    let mut y = 0;
    while y < height {
        let dy = (V::splat(int(y)) - cy) * s;
        let row = &mut out[y * width..(y + 1) * width];
        let mut x = 0;
        while x < width {
            let dx = (V::splat(int(x)) + V::indexed() - cx) * s;
            window.eval_radial::<P, V>(dx.mul_adde(dx, dy * dy)).copy_to_slice_partial(&mut row[x..]);
            x += V::LANES;
        }
        y += 1;
    }
}
