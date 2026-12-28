//! Ambisonics in the AmbiX convention: ACN channel order, SN3D normalization.
//!
//! Order `L` uses `N = (L + 1)^2` channels. Channel `l (l + 1) + m` carries the real
//! spherical harmonic of degree `l` and order `m`, with `m < 0` the sine terms and no
//! Condon-Shortley phase. The frame is `x` front, `y` left, `z` up, so the first-order
//! channels are `W = 1`, `Y = y`, `Z = z`, `X = x` for a unit source direction.
//!
//! # Layouts
//!
//! Stages meet in plain memory, so each picks its own lane axis and no audio-rate data
//! is ever transposed:
//!
//! | Buffer | Layout | Written by | Lanes there |
//! |---|---|---|---|
//! | sources `S` | `[T][G]`, voices contiguous per sample | voice synthesis | voices |
//! | weights `W` | `[G][N]`, one row of channel gains per voice | [`Encoder::encode`] | voices, then transposed in registers |
//! | bus `B` | `[T][N]`, one frame of channels per sample | [`encode_block`] | channels |
//!
//! Encoding is the GEMM `B += S W`: [`encode_block`] holds a tile of bus frames in
//! registers and broadcasts each voice sample against that voice's weight row, so every
//! lane of every FMA is useful. Everything is generic over the vector traits, so `f32`,
//! `f64` and composites such as `Dual` run the same code.

use thermite::element::FloatElement;
use thermite::generic_array::GenericArray;
use thermite::math::PrimalProjection;
use thermite::prelude::*;
use thermite_special::{RealSpecialMath, ShTable};

/// Per-degree SN3D gains `$g_\ell = \sqrt{4\pi / (2\ell + 1)}$`, entry `l` for
/// `l <= L` (the array is sized `N` because `L + 1` is not a const argument).
#[inline(always)]
#[thermite::no_panic]
fn sn3d_gains<P: FloatVector, const L: usize, const N: usize>() -> [P; N] {
    let four_pi = P::PI * thermite::const_splat!(int <P::Element>: 4);
    let mut g = [P::ZERO; N];
    let mut two_l_1 = P::ONE;
    for l in 0..=L {
        g[l] = (four_pi / two_l_1).sqrt();
        two_l_1 = two_l_1 + P::TWO;
    }
    g
}

/// SN3D ambisonic encoder of order `L` with `N = (L + 1)^2` channels, evaluating one
/// source direction per lane of `V`.
///
/// The SH kernel in `thermite-special` is orthonormal, and SN3D rescales degree `l` by
/// `$g_\ell = \sqrt{4\pi / (2\ell + 1)}$`, which makes `W = 1` and the first-order
/// channels the plain direction components. Rather than multiplying every output, the
/// gains are folded into the kernel's recurrence coefficients once, here, and the
/// encoder evaluates from that table (`spherical_harmonics_with`).
///
/// Folding works because the kernel writes each column's recurrence value straight
/// out (times `cos`/`sin` of `m` phi, which do not depend on the degree). Scaling degree
/// `l`'s values by `g_l` is then: diagonal `qmm[m] *= g_m`, first step
/// `em[m] *= g_{m+1} / g_m`, and in the three-term step `a *= g_l / g_{l-1}`,
/// `nb *= g_l / g_{l-2}`. The derivative ratios stay within one degree, so they are
/// unchanged.
#[derive(Debug, Clone)]
pub struct Encoder<V: PrimalProjection, const L: usize, const N: usize> {
    table: ShTable<V::Primal, N>,
}

#[thermite::no_panic_all]
impl<V: RealSpecialMath, const L: usize, const N: usize> Default for Encoder<V, L, N> {
    #[inline(always)]
    #[may_panic]
    fn default() -> Self {
        Self::new()
    }
}

#[thermite::no_panic_all]
impl<V: RealSpecialMath, const L: usize, const N: usize> Encoder<V, L, N> {
    /// Builds the gain-folded table. `N` must be `(L + 1)^2` and a multiple of
    /// `V::LANES` (checked at compile time).
    #[inline(always)]
    #[may_panic]
    pub fn new() -> Self {
        const {
            assert!(N == (L + 1) * (L + 1), "N must be (L + 1)^2");
            assert!(N % V::LANES == 0, "the lane count must divide the channel count");
        };

        let mut table = ShTable::<V::Primal, N>::zeroed();
        V::spherical_harmonics_table::<L, N, false>(&mut table);

        let g = sn3d_gains::<V::Primal, L, N>();
        for m in 0..=L {
            table.qmm[m] = table.qmm[m] * g[m];
            if m < L {
                table.em[m] = table.em[m] * (g[m + 1] / g[m]);
            }
        }
        for l in 2..=L {
            for m in 0..=l - 2 {
                let k = l * (l + 1) / 2 + m;
                table.a[k] = table.a[k] * (g[l] / g[l - 1]);
                table.nb[k] = table.nb[k] * (g[l] / g[l - 2]);
            }
        }

        Self { table }
    }

    /// Writes weight rows for up to `V::LANES` sources, one per lane of `(x, y, z)`.
    ///
    /// `out` holds `out.len() / N` rows of `N` channel gains. Row `q` is the source in
    /// lane `q`, and lanes past the last row are ignored. Directions must be unit length.
    /// nothing renormalizes.
    ///
    /// The SH kernel runs across sources (one vector per channel). Each `LANES x LANES`
    /// block is then transposed in registers so rows store contiguously.
    ///
    /// # Panics
    ///
    /// If `out.len()` is not a multiple of `N` or holds more than `V::LANES` rows.
    #[inline(always)]
    #[may_panic]
    pub fn encode(&self, x: V, y: V, z: V, out: &mut [V::Element]) {
        let k = V::LANES;
        let rows = out.len() / N;
        assert!(out.len() == rows * N && rows <= k, "out is not up to LANES rows of N");

        // SN3D directly: the gains are in the table.
        let mut sh = [V::ZERO; N];
        V::spherical_harmonics_with::<L, N>(&self.table, x, y, z, &mut sh);
        // SAFETY: just checked.
        unsafe { self.store_rows(&sh, rows, out) };
    }

    /// [`encode`](Self::encode) with per-source, per-degree gains: channel `c` of
    /// degree `l` is scaled by `gains[l]` (entries `0..=L`, lanes = sources). Folds the
    /// distance gain and the spread ([`cap_gains`](super::distance::cap_gains)) into
    /// the weight rows at block rate, so they cost nothing at audio rate.
    ///
    /// # Panics
    ///
    /// As [`encode`](Self::encode).
    #[inline(always)]
    #[may_panic]
    pub fn encode_scaled(&self, x: V, y: V, z: V, gains: &[V; N], out: &mut [V::Element]) {
        let rows = out.len() / N;
        assert!(
            out.len() == rows * N && rows <= V::LANES,
            "out is not up to LANES rows of N"
        );
        let mut sh = [V::ZERO; N];
        V::spherical_harmonics_with::<L, N>(&self.table, x, y, z, &mut sh);
        let mut c = 0;
        for (l, g) in gains.iter().enumerate().take(L + 1) {
            for _ in 0..2 * l + 1 {
                sh[c] *= *g;
                c += 1;
            }
        }
        // SAFETY: just checked.
        unsafe { self.store_rows(&sh, rows, out) };
    }

    /// Stores `sh` (channels, lanes = sources) as `rows` weight rows of `out`.
    ///
    /// # Safety
    ///
    /// `out` holds at least `rows * N` elements and `rows <= V::LANES`.
    #[inline(always)]
    unsafe fn store_rows(&self, sh: &[V; N], rows: usize, out: &mut [V::Element]) {
        const { assert!(N % V::LANES == 0, "the lane count must divide the channel count") };
        let k = V::LANES;
        // One transpose per `k`-channel block, written out as literal blocks so every
        // index into `sh` folds and it stays in registers. A runtime block loop (which
        // LLVM declines to unroll: the body is a whole transpose) spilled `sh` to the
        // stack, leaving the encoder store-bound (llvm-mca, 2026-10-07).
        macro_rules! blocks {
            ($($b:literal)*) => {$(
                if const { $b * V::LANES < N } {
                    // SAFETY: the caller's contract, and `base + LANES <= N` since
                    // LANES divides N.
                    unsafe { self.store_block(sh, $b * V::LANES, rows, out) };
                }
            )*};
        }
        blocks!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15);

        // Narrow vectors at high orders (more than 16 blocks): the rest as a loop.
        if const { 16 * V::LANES < N } {
            let mut base = 16 * k;
            // `base + k <= N` is `base < N` for multiples of `k`, spelled so the
            // slice of `sh` needs no check.
            while base + k <= N {
                // SAFETY: the caller's contract, and `base + LANES <= N`.
                unsafe { self.store_block(sh, base, rows, out) };
                base += k;
            }
        }
    }

    /// Transposes channels `base..base + LANES` of `sh` (lanes = sources) and stores
    /// source `q`'s slice of them into row `q` of `out`.
    ///
    /// # Safety
    ///
    /// `out` holds at least `rows * N` elements, `rows <= V::LANES` and
    /// `base + V::LANES <= N`.
    #[inline(always)]
    unsafe fn store_block(&self, sh: &[V; N], base: usize, rows: usize, out: &mut [V::Element]) {
        let k = V::LANES;
        // The block is written element by element into uninitialized storage:
        // `GenericArray::from_slice(..).clone()` keeps a length check that does not
        // fold, and this has no `memcpy` call.
        let mut block = core::mem::MaybeUninit::<GenericArray<V, V::Lanes>>::uninit();
        let dst = block.as_mut_ptr().cast::<V>();
        let mut i = 0;
        while i < k {
            // SAFETY: `base + i < base + LANES <= N` per this function's contract, and
            // `i < LANES` is inside the array.
            unsafe { dst.add(i).write(*sh.get_unchecked(base + i)) };
            i += 1;
        }
        // SAFETY: all `LANES` elements were written above.
        let t = V::transpose_lanes(unsafe { block.assume_init() });
        let out = out.as_mut_ptr();
        if rows == k {
            // Full block: a constant trip count, so `t` is indexed by literals only.
            for q in 0..k {
                // SAFETY: `q < rows`, so `q * N + base + k <= rows * N <= out.len()`.
                unsafe { t[q].store_unaligned(out.add(q * N + base)) };
            }
        } else {
            for (q, v) in t.iter().take(rows).enumerate() {
                // SAFETY: as above.
                unsafe { v.store_unaligned(out.add(q * N + base)) };
            }
        }
    }
}

/// Mixes voices into the bus: `B[t][c] += sum_g S[t][g] W[g][c]`.
///
/// Frames `F` hold one sample of all channels, `F::LANES == N`. `weights` is `[G][N]`
/// ([`Encoder::encode`]), `sources` is `[T][G]` (one sample of every voice, contiguous,
/// as voice synthesis writes it) and `bus` is `[T][N]`, with `G = weights.len() / N` and
/// `T = bus.len() / N`.
///
/// # Panics
///
/// If the buffer lengths do not agree.
#[thermite::dispatch(F)]
pub fn encode_block<F: FloatVector>(weights: &[F::Element], sources: &[F::Element], bus: &mut [F::Element]) {
    mix::<F>(weights, sources, bus);
}

/// Frames per weight step in [`encode_block_ramped`].
const RAMP_STEP: usize = 16;

/// [`encode_block`] with the weights moving from `from` to `to` across the block, so
/// moving sources do not zipper: frames are mixed in steps of 16 with weights `from +
/// t (to - from)`, `t = (s + 1) / steps` for step `s` (the last step uses `to`). Encode
/// each source at its block-start and block-end directions. Pass this block's `to` as
/// the next block's `from`. `scratch` holds the blended weights (`from.len()` elements).
///
/// # Panics
///
/// If `from`, `to` and `scratch` differ in length or the buffer lengths do not agree.
#[thermite::dispatch(F)]
pub fn encode_block_ramped<F: FloatVector>(
    from: &[F::Element],
    to: &[F::Element],
    sources: &[F::Element],
    bus: &mut [F::Element],
    scratch: &mut [F::Element],
) {
    let n = F::LANES;
    assert!(
        from.len() == to.len() && scratch.len() == from.len(),
        "weight and scratch lengths differ"
    );
    let g = from.len() / n;
    let frames = bus.len() / n;
    assert_eq!(sources.len(), frames * g, "sources are not T x G");
    if frames == 0 || g == 0 {
        return;
    }
    let steps = frames.div_ceil(RAMP_STEP);
    let total = <F::Element as thermite::element::FloatElement>::from_int(steps as thermite::LargeInt);
    for (s, (src, out)) in sources
        .chunks(RAMP_STEP * g)
        .zip(bus.chunks_mut(RAMP_STEP * n))
        .enumerate()
    {
        let t =
            F::splat(<F::Element as thermite::element::FloatElement>::from_int((s + 1) as thermite::LargeInt) / total);
        for ((a, b), w) in from
            .chunks_exact(n)
            .zip(to.chunks_exact(n))
            .zip(scratch.chunks_exact_mut(n))
        {
            let a = F::from_slice(a);
            (F::from_slice(b) - a).mul_adde(t, a).copy_to_slice(w);
        }
        mix::<F>(scratch, src, out);
    }
}

/// `c[t] += sum_j a[t][j] * rows[j]`, rows and `c` in frames of `F::LANES`: the GEMM
/// that encoding and decoding both are.
///
/// Four output frames stay in registers while the `j` loop runs, so each row is loaded
/// once per four samples, each `a` element is one broadcast load, and the four
/// accumulator chains are independent.
#[inline(always)]
pub(crate) fn mix<F: FloatVector>(rows: &[F::Element], a: &[F::Element], c: &mut [F::Element]) {
    let n = F::LANES;
    let k = rows.len() / n;
    let len = c.len() / n;
    assert!(
        rows.len() == k * n && c.len() == len * n,
        "rows or output is not a whole number of frames"
    );
    assert_eq!(a.len(), len * k, "input is not T x K");

    let mut t = 0;
    while t + 4 <= len {
        // SAFETY: the slices are exactly `4 * k` and `4 * n` long.
        unsafe { mix_step::<F, 4>(rows, &a[t * k..][..4 * k], &mut c[t * n..][..4 * n]) };
        t += 4;
    }
    while t < len {
        // SAFETY: the slices are exactly `k` and `n` long.
        unsafe { mix_step::<F, 1>(rows, &a[t * k..][..k], &mut c[t * n..][..n]) };
        t += 1;
    }
}

/// `S` samples of [`mix`]: `a` is `S x K`, `c` is `S x LANES`.
///
/// # Safety
///
/// With `k = rows.len() / F::LANES`, `a` holds at least `S * k` elements and `c` at
/// least `S * F::LANES`.
#[inline(always)]
#[thermite::no_panic]
unsafe fn mix_step<F: FloatVector, const S: usize>(rows: &[F::Element], a: &[F::Element], c: &mut [F::Element]) {
    let n = F::LANES;
    let k = rows.len() / n;

    // One exact-length input row per sample: `a_rows[s][j]` is read for `j < k`.
    let mut a_rows: [&[F::Element]; S] = [&[]; S];
    let mut acc = [F::ZERO; S];
    for s in 0..S {
        // SAFETY: `s < S`, so `s * k + k <= a.len()` and `s * n + n <= c.len()`.
        unsafe {
            a_rows[s] = a.get_unchecked(s * k..s * k + k);
            acc[s] = F::load_unaligned(c.as_ptr().add(s * n));
        }
    }
    for (j, row) in rows.chunks_exact(n).enumerate() {
        let row = F::from_slice(row);
        for s in 0..S {
            // SAFETY: `rows` has `k` whole frames, so `j < k == a_rows[s].len()`.
            acc[s] = row.mul_adde(F::splat(unsafe { *a_rows[s].get_unchecked(j) }), acc[s]);
        }
    }
    for s in 0..S {
        // SAFETY: as in the first loop.
        unsafe { acc[s].store_unaligned(c.as_mut_ptr().add(s * n)) };
    }
}

/// A linear decoder from `N`-channel frames to up to `N` outputs, stored by column.
///
/// Column `c` is a frame whose lane `r` is output `r`'s coefficient for channel `c`, so
/// decoding one sample is `$\sum_c \mathrm{col}_c \, b_c$` with `b_c` one broadcast load
/// of the bus: `N` FMAs, no horizontal reduction. Columns are kept as plain elements,
/// the same row layout encoding weights use, so both run one kernel.
#[derive(Debug, Clone, Copy)]
pub struct Decoder<F: GenericVector, const N: usize> {
    columns: [[F::Element; N]; N],
}

#[thermite::no_panic_all]
impl<F: FloatVector, const N: usize> Decoder<F, N> {
    /// Builds a decoder from up to `N` rows, one per output. Row `r` is a frame whose
    /// lane `c` is that output's coefficient for channel `c`. Missing rows decode to
    /// silent outputs.
    ///
    /// # Panics
    ///
    /// If more than `N` rows are given.
    #[inline(always)]
    #[may_panic]
    pub fn from_rows(rows: &[F]) -> Self {
        const { assert!(F::LANES == N, "a frame holds exactly one lane per channel") };
        assert!(rows.len() <= N, "more outputs than lanes");

        let mut frames = GenericArray::<F, F::Lanes>::default();
        for r in 0..rows.len() {
            frames[r] = rows[r];
        }
        let frames = F::transpose_lanes(frames);

        let mut columns = [[F::ZERO.extractv(0); N]; N];
        for c in 0..N {
            frames[c].copy_to_slice(&mut columns[c]);
        }
        Self { columns }
    }

    /// A decoder from its columns directly: `columns[c][r]` is output `r`'s coefficient
    /// for channel `c` (the transpose of a row-major matrix `M[r][c]`).
    #[inline(always)]
    pub fn from_columns(columns: [[F::Element; N]; N]) -> Self {
        Self { columns }
    }

    /// Row `c` is column `c`: lane `r` is output `r`'s coefficient for channel `c`.
    #[inline(always)]
    pub fn columns(&self) -> &[[F::Element; N]; N] {
        &self.columns
    }
}

/// Decodes the bus: `out[t] += decoder * B[t]`, lane `r` of output frame `t` being
/// output `r`. `bus` and `out` are both `[T][N]`.
///
/// The same kernel as [`encode_block`], with the decoder's columns as the rows.
///
/// # Panics
///
/// If `bus` and `out` differ in length or are not whole frames.
#[thermite::dispatch(F)]
pub fn decode_block<F: FloatVector, const N: usize>(
    decoder: &Decoder<F, N>,
    bus: &[F::Element],
    out: &mut [F::Element],
) {
    assert_eq!(out.len(), bus.len(), "out and bus lengths differ");
    mix::<F>(decoder.columns.as_flattened(), bus, out);
}

/// Frame with `values[k]` in lane `k` and zero elsewhere.
#[inline(always)]
#[thermite::no_panic]
fn lanes<V: FloatVector>(values: &[V::Element]) -> V {
    let idx = V::indexed();
    let mut out = V::ZERO;
    let mut lane = V::ZERO;
    for &v in values {
        out = idx.cmp_eq(lane).select(V::splat(v), out);
        lane = lane + V::ONE;
    }
    out
}

/// A first-order virtual microphone aimed along unit vector `dir`, as one decoder row.
///
/// The polar pattern is `$p + (1 - p) \cos\theta$`: `p = 1` omni, `p = 1/2` cardioid,
/// `p = 0` figure-eight. Only the four first-order lanes are nonzero.
#[inline(always)]
#[thermite::no_panic]
pub fn virtual_mic<F: FloatVector>(dir: [F::Element; 3], p: F::Element) -> F
where
    F::Element: FloatElement,
{
    let q = F::Element::ONE - p;
    lanes::<F>(&[p, q * dir[1], q * dir[2], q * dir[0]])
}

/// max-rE weights as a frame: lane `c` holds `$a_l$` for channel `c`'s degree `l`.
///
/// Multiply a decoder row by this before [`Decoder::from_rows`]. See [`max_re_weight`].
#[inline(always)]
#[thermite::no_panic]
pub fn max_re_frame<F: FloatVector, const L: usize>() -> F
where
    F::Element: FloatElement,
{
    let l_of = F::indexed().sqrt().floor();
    let mut out = F::ZERO;
    let mut l_vec = F::ZERO;
    for l in 0..=L {
        out = l_of
            .cmp_eq(l_vec)
            .select(F::splat(max_re_weight::<F::Element>(L, l)), out);
        l_vec = l_vec + F::ONE;
    }
    out
}

/// max-rE weight `$a_l = P_l(r_E)$` for degree `l` of an order-`order` decoder.
///
/// `$r_E$` is the largest root of `$P_{order+1}$` (Zotter and Frank, "All-Round
/// Ambisonic Panning and Decoding", JAES 2012), found here by Newton's method from 1,
/// which converges monotonically because every root of a Legendre polynomial lies
/// below its largest. Applied per degree on the decoder side, it trades a little
/// on-axis sharpness for maximal energy concentration toward the source.
///
/// The weights are not energy-normalized. A decoder scales its output to taste.
#[inline(always)]
pub fn max_re_weight<F: FloatElement>(order: usize, l: usize) -> F {
    assert!(l <= order, "degree exceeds order");

    let n = order + 1;
    let mut r = F::ONE;
    for _ in 0..64 {
        let (p, dp) = legendre(n, r);
        let next = r - p / dp;
        if !(next < r) {
            break;
        }
        r = next;
    }
    legendre(l, r).0
}

/// `$(P_n(x), P_n'(x))$` by Bonnet's recurrence, with
/// `$P_{k+1}' = P_{k-1}' + (2k + 1) P_k$` for the derivative.
#[inline(always)]
#[thermite::no_panic]
fn legendre<F: FloatElement>(n: usize, x: F) -> (F, F) {
    if n == 0 {
        return (F::ONE, F::ZERO);
    }
    let (mut p0, mut p1) = (F::ONE, x);
    let (mut d0, mut d1) = (F::ZERO, F::ONE);
    for k in 1..n {
        let kf = F::from_int(k as thermite::LargeInt);
        let two_k1 = F::from_int(2 * k as thermite::LargeInt + 1);
        let p2 = (two_k1 * x * p1 - kf * p0) / (kf + F::ONE);
        let d2 = d0 + two_k1 * p1;
        (p0, p1) = (p1, p2);
        (d0, d1) = (d1, d2);
    }
    (p1, d1)
}
