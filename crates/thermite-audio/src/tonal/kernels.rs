//! SIMD kernels of the key detector. Lanes run along FFT bins, semitone bands or keys.

use thermite::LargeInt;
use thermite::math::RealMath;
use thermite::prelude::*;

/// Bands on each side of a band in the whitening window: one octave in all.
pub(super) const REACH: usize = 6;

/// `mag = |re + i im|` over `mag.len()` bins, a whole number of vectors.
#[thermite::dispatch(V, outline)]
pub(super) fn magnitudes<V: FloatVector>(re: &[V::Element], im: &[V::Element], mag: &mut [V::Element]) {
    let l = V::LANES;
    let mut i = 0;
    while i + l <= mag.len() {
        let (a, b) = (V::from_slice(&re[i..]), V::from_slice(&im[i..]));
        a.mul_adde(a, b * b).sqrt().copy_to_slice(&mut mag[i..]);
        i += l;
    }
}

/// Tuning evidence of one spectrum (Dressler and Streich, "Tuning Frequency Estimation
/// Using Circular Statistics", ISMIR 2007): over the local maxima of `mag` in bins
/// `lo..hi` (a whole number of vectors, `lo >= 2`) above `floor`, refined by a parabola
/// through the log magnitudes, the magnitude-weighted sums of `cos` and `sin` of `2 pi`
/// times the peak's offset in semitones from the nearest equal-tempered pitch, and the
/// sum of the weights. `pitch[k]` is bin `k`'s pitch in semitones from A4 and `inv_k[k]
/// = 1 / k`. `lmag` is scratch. All are readable a vector past `hi`.
#[thermite::dispatch(V, outline)]
#[allow(clippy::too_many_arguments)]
pub(super) fn tuning_evidence<V: RealMath>(
    mag: &[V::Element],
    lmag: &mut [V::Element],
    pitch: &[V::Element],
    inv_k: &[V::Element],
    lo: usize,
    hi: usize,
    floor: V::Element,
) -> [V::Element; 3] {
    let l = V::LANES;
    let mut k = lo - 1;
    while k <= hi {
        V::from_slice(&mag[k..]).max(V::MIN_POSITIVE).ln().copy_to_slice(&mut lmag[k..]);
        k += l;
    }
    let f = V::splat(floor);
    let semitones = V::LOG2_E * V::splat(V::Element::from_int(12));
    let (mut zc, mut zs, mut w) = (V::ZERO, V::ZERO, V::ZERO);
    let mut k = lo;
    while k < hi {
        let a = V::from_slice(&lmag[k - 1..]);
        let b = V::from_slice(&lmag[k..]);
        let g = V::from_slice(&lmag[k + 1..]);
        let m = V::from_slice(&mag[k..]);
        let peak = b.cmp_gt(a) & b.cmp_ge(g) & m.cmp_gt(f);
        // Vertex of the parabola through the three log magnitudes, in bins from `k`.
        // Its denominator is negative at a peak.
        let delta = peak.select(V::HALF * (a - g) / (a - (b + b) + g), V::ZERO);
        let p = (delta * V::from_slice(&inv_k[k..])).ln_1p().mul_adde(semitones, V::from_slice(&pitch[k..]));
        let frac = p - p.round();
        let (s, c) = (frac + frac).sincos_pi();
        let wm = peak.select(m, V::ZERO);
        zc = wm.mul_adde(c, zc);
        zs = wm.mul_adde(s, zs);
        w += wm;
        k += l;
    }
    [zc.sum_elements(), zs.sum_elements(), w.sum_elements()]
}

/// Semitone spectrum: band `b` is the sum over bins `start[b]..start[b] + len[b]` (`len`
/// a whole number of vectors) of `mag` times a triangle reaching one semitone each side
/// of `centers[b] + tuning` semitones from A4. Returns the largest band.
#[thermite::dispatch(V, outline)]
pub(super) fn semitone_bands<V: FloatVector>(
    mag: &[V::Element],
    pitch: &[V::Element],
    start: &[usize],
    len: &[usize],
    centers: &[V::Element],
    tuning: V::Element,
    out: &mut [V::Element],
) -> V::Element {
    let l = V::LANES;
    let mut top = V::Element::ZERO;
    for b in 0..start.len() {
        let c = V::splat(centers[b] + tuning);
        let (s, n) = (start[b], len[b]);
        let mut acc = V::ZERO;
        let mut k = 0;
        while k < n {
            let w = (V::ONE - (V::from_slice(&pitch[s + k..]) - c).abs()).max(V::ZERO);
            acc = w.mul_adde(V::from_slice(&mag[s + k..]), acc);
            k += l;
        }
        let e = acc.sum_elements();
        out[b] = e;
        if e > top {
            top = e;
        }
    }
    top
}

/// Per element, the median of `slots` (odd) rows of `ring`, each `out.len()` long (a
/// whole number of vectors), into `out`: a past-only median filter over time, the
/// harmonic half of FitzGerald's median-filtering separation ("Harmonic/Percussive
/// Separation Using Median Filtering", DAFx 2010). Returns the largest output.
#[thermite::dispatch(V, outline)]
pub(super) fn median_rows<V: FloatVector>(ring: &[V::Element], slots: usize, out: &mut [V::Element]) -> V::Element {
    let l = V::LANES;
    let stride = out.len();
    let rank = V::splat(V::Element::from_int((slots / 2) as LargeInt));
    let mut top = V::ZERO;
    let mut i = 0;
    while i + l <= stride {
        let mut med = V::ZERO;
        for j in 0..slots {
            let x = V::from_slice(&ring[j * stride + i..]);
            // Rank of row `j` among the rows, ties broken by row index, so exactly one
            // row has each rank.
            let mut below = V::ZERO;
            for t in 0..j {
                below += V::from_slice(&ring[t * stride + i..]).cmp_le(x).select(V::ONE, V::ZERO);
            }
            for t in j + 1..slots {
                below += V::from_slice(&ring[t * stride + i..]).cmp_lt(x).select(V::ONE, V::ZERO);
            }
            med = below.cmp_eq(rank).select(x, med);
        }
        med.copy_to_slice(&mut out[i..]);
        top = top.max(med);
        i += l;
    }
    top.max_element()
}

/// `x = ln(1 + gamma x)` over whole vectors.
#[thermite::dispatch(V, outline)]
pub(super) fn compress<V: RealMath>(x: &mut [V::Element], gamma: V::Element) {
    let l = V::LANES;
    let g = V::splat(gamma);
    let mut i = 0;
    while i + l <= x.len() {
        (V::from_slice(&x[i..]) * g).ln_1p().copy_to_slice(&mut x[i..]);
        i += l;
    }
}

/// Running standardisation of a semitone spectrum (Mauch and Dixon, "Approximate Note
/// Transcription for the Improved Identification of Difficult Chords", ISMIR 2010):
/// with `mean` and `sd` the window-weighted mean and standard deviation over the bands
/// within [`REACH`] of a band, `out = (x - mean) / sd` where `x > mean`, else 0. Bands
/// nearer an end than [`REACH`] take the nearest full window's statistics.
///
/// `x` holds the `n >= 2 REACH + 1` bands from index [`REACH`], zeros before, and is
/// readable to `n + 2 REACH` rounded up to a whole vector. `window` has `2 REACH + 1`
/// weights summing to 1. `mean`, `sd` and `out` are `n` rounded up to whole vectors.
#[thermite::dispatch(V, outline)]
pub(super) fn whiten<V: FloatVector>(
    x: &[V::Element],
    n: usize,
    window: &[V::Element; 2 * REACH + 1],
    mean: &mut [V::Element],
    sd: &mut [V::Element],
    out: &mut [V::Element],
) {
    let l = V::LANES;
    let mut i = 0;
    while i < n {
        let (mut mu, mut sq) = (V::ZERO, V::ZERO);
        for j in 0..2 * REACH + 1 {
            let v = V::from_slice(&x[i + j..]);
            let h = V::splat(window[j]);
            mu = h.mul_adde(v, mu);
            sq = (h * v).mul_adde(v, sq);
        }
        mu.copy_to_slice(&mut mean[i..]);
        (-mu).mul_adde(mu, sq).max(V::ZERO).sqrt().copy_to_slice(&mut sd[i..]);
        i += l;
    }
    for i in 0..REACH {
        (mean[i], sd[i]) = (mean[REACH], sd[REACH]);
        let e = n - 1 - i;
        (mean[e], sd[e]) = (mean[n - 1 - REACH], sd[n - 1 - REACH]);
    }
    let mut i = 0;
    while i < n {
        let s = V::from_slice(&sd[i..]);
        let y = V::from_slice(&x[i + REACH..]) - V::from_slice(&mean[i..]);
        let keep = y.cmp_gt(V::ZERO) & s.cmp_gt(V::ZERO);
        keep.select(y / s, V::ZERO).copy_to_slice(&mut out[i..]);
        i += l;
    }
}

/// `out[j] = bias[j] + sum_i c[i] rows[i * out.len() + j]` (`out.len()` a whole number
/// of vectors).
#[thermite::dispatch(V, outline)]
pub(super) fn score_keys<V: FloatVector>(
    c: &[V::Element; 12],
    rows: &[V::Element],
    bias: &[V::Element],
    out: &mut [V::Element],
) {
    let l = V::LANES;
    let stride = out.len();
    let mut j = 0;
    while j + l <= stride {
        let mut acc = V::from_slice(&bias[j..]);
        for i in 0..12 {
            acc = V::splat(c[i]).mul_adde(V::from_slice(&rows[i * stride + j..]), acc);
        }
        acc.copy_to_slice(&mut out[j..]);
        j += l;
    }
}

/// One step of a forward filter over keys: `alpha_k <- e_k (stay alpha_k + leave (1 -
/// alpha_k)) live_k`, with emissions `e_k = exp(beta (r_k - r_max))`, then normalized to
/// unit sum. `live` is 1 on keys and 0 on padding lanes.
#[thermite::dispatch(V, outline)]
#[allow(clippy::too_many_arguments)]
pub(super) fn forward_step<V: RealMath>(
    alpha: &mut [V::Element],
    r: &[V::Element],
    live: &[V::Element],
    r_max: V::Element,
    beta: V::Element,
    stay: V::Element,
    leave: V::Element,
) {
    let l = V::LANES;
    let (b, rm, s, lv) = (V::splat(beta), V::splat(r_max), V::splat(stay), V::splat(leave));
    let mut total = V::ZERO;
    let mut j = 0;
    while j + l <= alpha.len() {
        let a = V::from_slice(&alpha[j..]);
        let e = (b * (V::from_slice(&r[j..]) - rm)).exp() * V::from_slice(&live[j..]);
        let prior = (s - lv).mul_adde(a, lv);
        let next = e * prior;
        next.copy_to_slice(&mut alpha[j..]);
        total += next;
        j += l;
    }
    let inv = V::splat(V::Element::ONE / total.sum_elements());
    let mut j = 0;
    while j + l <= alpha.len() {
        (V::from_slice(&alpha[j..]) * inv).copy_to_slice(&mut alpha[j..]);
        j += l;
    }
}
