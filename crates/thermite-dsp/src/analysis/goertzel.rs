//! Single DFT bins of one stream, lanes = bins: the Goertzel recurrence over a block, and
//! the sliding DFT over the last `N` samples.

use alloc::vec;
use alloc::vec::Vec;

use thermite::math::TranscendentalMath;
use thermite::prelude::*;

/// DFT values `$X(f) = \sum_n x_n e^{-2 \pi i f n}$` of one stream at a frequency per lane
/// (cycles per sample, any real value: not limited to bin centres), by Goertzel's
/// recurrence `$s_n = x_n + 2 \cos(2 \pi f) s_{n-1} - s_{n-2}$`: one multiply-add per
/// sample per vector of frequencies, then one complex rotation at the end.
///
/// The recurrence has a double pole near `z = 1` for frequencies near 0 (and near
/// `z = -1` near 1/2), so its rounding grows like `$n / \sin 2\pi f$`. For long blocks at
/// very low frequencies prefer an FFT or a shorter block.
#[derive(Debug, Clone, Copy)]
pub struct Goertzel<V> {
    twice_cos: V,
    /// `2 f`: the angle per sample over pi.
    angle: V,
    cos: V,
    sin: V,
    s1: V,
    s2: V,
    n: usize,
}

#[thermite::no_panic_all]
impl<V: TranscendentalMath> Goertzel<V> {
    /// A bank at frequencies `f` (cycles per sample, per lane), with no samples yet.
    #[inline(always)]
    pub fn new(f: V) -> Self {
        let (sin, cos) = (f + f).sincos_pi();
        Self {
            twice_cos: cos + cos,
            angle: f + f,
            cos,
            sin,
            s1: V::ZERO,
            s2: V::ZERO,
            n: 0,
        }
    }

    /// Adds samples (the same stream in every lane).
    #[inline(always)]
    pub fn process(&mut self, x: &[V::Element]) {
        goertzel_block(self, x);
    }

    /// Samples since the last [`reset`](Self::reset).
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.n
    }

    /// No samples yet.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// `$X(f)$` over the samples so far, as (real, imaginary) per lane. With `$y = s_{N-1}
    /// - e^{-i\omega} s_{N-2} = \sum_n x_n e^{i\omega(N-1-n)}$`, `$X = e^{-i\omega(N-1)} y$`.
    #[inline(always)]
    pub fn dft(&self) -> (V, V) {
        // y = s1 - (cos - i sin) s2.
        let (yr, yi) = (self.cos.nmul_adde(self.s2, self.s1), self.sin * self.s2);
        // e^{-i w (N - 1)}: w (N - 1) / pi = 2 f (N - 1). The product rounds by far more than
        // the phase needs on a long block, so keep its error, reduce the high part by the
        // period 2 (exact) and only then add the two.
        let m = V::splat(<V::Element as FloatElement>::from_int(self.n.saturating_sub(1) as thermite::LargeInt));
        let (p, e) = crate::policy::two_prod(self.angle, m);
        let r = p - (p * V::HALF).round() * V::TWO;
        let (s, c) = (r + e).sincos_pi();
        (c.mul_adde(yr, s * yi), c.mul_sube(yi, s * yr))
    }

    /// `$|X(f)|^2$` without the final rotation: `$s_1^2 + s_2^2 - 2 \cos\omega\, s_1 s_2$`.
    #[inline(always)]
    pub fn power(&self) -> V {
        let p = self.s1.mul_adde(self.s1, self.s2 * self.s2);
        (self.twice_cos * self.s1).nmul_adde(self.s2, p)
    }

    /// Clears the state for a new block.
    #[inline(always)]
    pub fn reset(&mut self) {
        (self.s1, self.s2, self.n) = (V::ZERO, V::ZERO, 0);
    }
}

#[thermite::dispatch(V, outline)]
#[thermite::no_panic]
fn goertzel_block<V: TranscendentalMath>(g: &mut Goertzel<V>, x: &[V::Element]) {
    let (mut s1, mut s2) = (g.s1, g.s2);
    for &v in x {
        let s0 = g.twice_cos.mul_adde(s1, V::splat(v) - s2);
        (s2, s1) = (s1, s0);
    }
    (g.s1, g.s2) = (s1, s2);
    g.n += x.len();
}

/// The sliding DFT of one stream, lanes = bins: after each sample, bin `$k$` (per lane, an
/// integer in `0..N`) of the DFT of the last `N` samples, `$X_k = \sum_{m=0}^{N-1}
/// x_{n-N+1+m} e^{-2\pi i k m / N}$`.
///
/// This is the modulated sliding DFT (K. Duda, "Accurate, guaranteed stable, sliding
/// discrete Fourier transform", IEEE Signal Processing Magazine 27(6), 2010): the input
/// difference `$x_n - x_{n-N}$` is multiplied by the exact twiddle `$e^{-2\pi i k n / N}$`
/// from a table (index `$kn \bmod N$`) and accumulated, so there is no pole on the unit
/// circle (the textbook sliding DFT's recursion through `$e^{2\pi i k / N}$` drifts). The
/// accumulator's rounding is a random walk, and [`resync`](Self::resync) restarts it from the
/// window exactly.
#[derive(Debug, Clone)]
pub struct SlidingDft<V: FloatVector> {
    /// `cos(2 pi j / N)` and `sin(2 pi j / N)`, `j < N`.
    cos: Vec<V::Element>,
    sin: Vec<V::Element>,
    /// Bin per lane.
    k: Vec<usize>,
    /// Ring of the last N samples.
    ring: Vec<V::Element>,
    pos: usize,
    /// Accumulated modulated sum, real and imaginary.
    re: V,
    im: V,
    /// Samples seen, mod N.
    n: usize,
    /// Per lane, the twiddle index `k n mod N`, stepped by `k` each sample.
    idx: Vec<usize>,
    /// The twiddles at `idx`: `cos` and `sin` of `2 pi k n / N`.
    tw: (V, V),
}

#[thermite::no_panic_all]
impl<V: TranscendentalMath> SlidingDft<V> {
    /// A sliding DFT of length `n` reporting bin `bins[lane]` in each lane (`bins` has
    /// `V::LANES` entries), on an all-zero history.
    ///
    /// # Panics
    ///
    /// If `n` is zero or `bins` does not have one bin per lane.
    // RULE ZERO: construction only; the twiddle table is the dispatched `sdft_table`,
    // the rest is allocation and one lane gather.
    #[may_panic]
    pub fn new(n: usize, bins: &[usize]) -> Self {
        assert!(n > 0 && bins.len() == V::LANES, "need a length and one bin per lane");
        let (cos, sin) = sdft_table::<V>(n);
        let mut sdft = Self {
            cos,
            sin,
            k: bins.iter().map(|&b| b % n).collect(),
            ring: vec![<V::Element as FloatElement>::from_int(0); n],
            pos: 0,
            re: V::ZERO,
            im: V::ZERO,
            n: 0,
            idx: vec![0; V::LANES],
            tw: (V::ZERO, V::ZERO),
        };
        sdft.tw = sdft.twiddles(0);
        sdft
    }

    /// Feeds one sample and returns the bins of the window ending with it, as (real,
    /// imaginary) per lane.
    #[inline(always)]
    pub fn tick(&mut self, x: V::Element) -> (V, V) {
        let len = self.ring.len();
        let Some(slot) = self.ring.get_mut(self.pos) else {
            return (V::ZERO, V::ZERO);
        };
        let d = V::splat(x - *slot);
        *slot = x;
        self.pos = if self.pos + 1 == len { 0 } else { self.pos + 1 };
        // Accumulate d e^{-2 pi i k n / N}.
        let (c, s) = self.tw;
        self.re = d.mul_adde(c, self.re);
        self.im = d.nmul_adde(s, self.im);
        self.n = if self.n + 1 == len { 0 } else { self.n + 1 };
        // The window starts at sample n - N + 1: rotate by e^{2 pi i k (n - N + 1) / N}
        // = e^{2 pi i k (n + 1) / N}, i.e. the twiddle index k (n + 1) mod N.
        let (c, s) = self.step_twiddles();
        self.tw = (c, s);
        (c.mul_sube(self.re, s * self.im), c.mul_adde(self.im, s * self.re))
    }

    /// Steps every lane's twiddle index by its bin (mod N, without a division) and
    /// returns the twiddles there.
    #[inline(always)]
    fn step_twiddles(&mut self) -> (V, V) {
        let len = self.ring.len();
        let (mut c, mut s) = (V::ZERO, V::ZERO);
        for lane in 0..V::LANES {
            let (Some(j), Some(&k)) = (self.idx.get_mut(lane), self.k.get(lane)) else {
                break;
            };
            // j, k < N, so one conditional subtraction reduces.
            let next = *j + k;
            *j = if next >= len { next - len } else { next };
            if let (Some(&cj), Some(&sj)) = (self.cos.get(*j), self.sin.get(*j)) {
                c = c.insertv(lane, cj);
                s = s.insertv(lane, sj);
            }
        }
        (c, s)
    }

    /// Recomputes the accumulator from the window directly, discarding accumulated
    /// rounding.
    #[inline(always)]
    pub fn resync(&mut self) {
        (self.re, self.im) = sdft_resync(self);
    }

    /// `cos` and `sin` of `2 pi k t / N` per lane.
    #[inline(always)]
    fn twiddles(&self, t: usize) -> (V, V) {
        let len = self.ring.len();
        let (mut c, mut s) = (V::ZERO, V::ZERO);
        for lane in 0..V::LANES {
            let Some(&k) = self.k.get(lane) else {
                break;
            };
            let j = twiddle_index(k, t, len);
            if let (Some(&cj), Some(&sj)) = (self.cos.get(j), self.sin.get(j)) {
                c = c.insertv(lane, cj);
                s = s.insertv(lane, sj);
            }
        }
        (c, s)
    }
}

/// `k t mod len` for `k, t < len <= 2^32` (0 for `len = 0`), in `u64`: the product can pass a
/// 32-bit `usize`.
#[inline(always)]
#[thermite::no_panic]
fn twiddle_index(k: usize, t: usize, len: usize) -> usize {
    if len == 0 {
        return 0;
    }
    ((k as u64).wrapping_mul(t as u64) % len as u64) as usize
}

/// `cos` and `sin` of `2 pi j / n`, `j < n`.
#[thermite::dispatch(V, outline)]
fn sdft_table<V: TranscendentalMath>(n: usize) -> (Vec<V::Element>, Vec<V::Element>) {
    let mut cos = Vec::with_capacity(n);
    let mut sin = Vec::with_capacity(n);
    let inv = <V::Element as FloatElement>::from_int(n as thermite::LargeInt);
    for j in 0..n {
        let t = V::splat(<V::Element as FloatElement>::from_int((2 * j) as thermite::LargeInt) / inv);
        let (s, c) = t.sincos_pi();
        cos.push(c.extractv(0));
        sin.push(s.extractv(0));
    }
    (cos, sin)
}

/// The accumulator of `dft` recomputed from its window.
#[thermite::dispatch(V, outline)]
#[thermite::no_panic]
fn sdft_resync<V: TranscendentalMath>(dft: &SlidingDft<V>) -> (V, V) {
    let len = dft.ring.len();
    let (mut re, mut im) = (V::ZERO, V::ZERO);
    // Sample at absolute index t (mod N) sits in ring slot t mod N relative to pos.
    // The accumulator equals sum over the window of x_t e^{-2 pi i k t / N}.
    for j in 0..len {
        // Window sample j (oldest first) has absolute index n - N + j = n + j (mod N).
        let t = (dft.n + j) % len;
        let x = V::splat(dft.ring[(dft.pos + j) % len]);
        let (c, s) = dft.twiddles(t);
        re = x.mul_adde(c, re);
        im = x.nmul_adde(s, im);
    }
    (re, im)
}
