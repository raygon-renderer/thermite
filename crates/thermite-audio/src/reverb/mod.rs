//! Reverberators. In the Schroeder, Freeverb, plate, velvet and allpass-loop types each
//! lane is an independent reverb (lanes share delay lengths). The FDNs ([`fdn`],
//! [`hadamard`]) instead put one delay line per lane, so a vector is one network.
//! A single Schroeder, Freeverb or allpass-loop instance (1-lane vectors) also runs one
//! stream with time in lanes through `process_stream`, a vector of consecutive samples
//! at a time.
//!
//! - [`schroeder`]: parallel lowpass combs into series allpasses (Schroeder, Moorer).
//! - [`freeverb`]: Jezar's Freeverb, stereo.
//! - [`plate`]: Dattorro's plate, mono in, stereo out.
//! - [`ir`]: synthetic impulse responses (band-decaying noise, diffuse ambisonic
//!   tails) for the convolvers in [`thermite_dsp::conv`].
//! - [`fdn`]: feedback delay network, one line per lane, per-band decay times.
//! - [`coherence`]: frequency-dependent interaural coherence for two decorrelated
//!   outputs (Menzer and Faller's mix, as allpass pairs).
//! - [`geq`]: octave-band loop absorption (two-stage shelves plus graphic EQ).
//! - [`velvet`]: velvet-noise reverbs (sparse random pulses): plain, band-split, dark,
//!   interleaved (IVN) and filtered (FVN).
//! - [`early`]: early-reflection tap sets (random scatterers, Moorer's hall,
//!   ambisonic encoding) for [`thermite_dsp::conv::SparseFir`].
//! - [`hadamard`]: FDN reverbs on lanes-as-lines Hadamard networks
//!   ([`HadamardReverb`](hadamard::HadamardReverb), the diffused and modulated
//!   [`DiffuseHadamardReverb`](hadamard::DiffuseHadamardReverb), the two-stage
//!   [`CascadeHadamardReverb`](hadamard::CascadeHadamardReverb)).
//! - [`allpass_loop`]: an allpass-loop stereo reverb.
//! - `analysis` (feature `alloc`): metrics for comparing reverbs (decay curves and
//!   times, echo density, coherence).
//! - `fit` (feature `alloc`): reverb models fitted to measured impulse responses
//!   (per-band decays over a noise floor).
//!
//! Each reverb keeps its delay memory in a caller's slice and has an allocated wrapper
//! with the `alloc` feature. The helpers here size and tune delay networks.

use thermite::const_splat;
use thermite::math::TranscendentalMath;
use thermite::math::policy::Policy;
use thermite::prelude::*;

use thermite_dsp::math::flush;

pub mod allpass_loop;
#[cfg(feature = "alloc")]
pub mod analysis;
pub mod coherence;
pub mod early;
pub mod fdn;
#[cfg(feature = "alloc")]
pub mod fit;
pub mod freeverb;
pub mod geq;
pub mod hadamard;
pub mod ir;
pub mod plate;
pub mod schroeder;
pub mod velvet;

/// One first-order section in transposed direct form II: `y = b0 x + s`, `s = b1 x - a1 y`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Section<V> {
    pub(crate) b0: V,
    pub(crate) b1: V,
    pub(crate) a1: V,
    pub(crate) s: V,
}

impl<V: FloatVector> Section<V> {
    /// Passes its input through.
    pub(crate) const IDENTITY: Self = Self {
        b0: V::ONE,
        b1: V::ZERO,
        a1: V::ZERO,
        s: V::ZERO,
    };

    /// The bilinear transform (`s = (1 - z^-1) / (1 + z^-1)`) of `(n1 s + n0) / (s + d0)`.
    #[inline(always)]
    pub(crate) fn bilinear(n1: V, n0: V, d0: V) -> Self {
        let r = V::ONE / (V::ONE + d0);
        Self {
            b0: (n1 + n0) * r,
            b1: (n0 - n1) * r,
            a1: (d0 - V::ONE) * r,
            s: V::ZERO,
        }
    }

    #[inline(always)]
    pub(crate) fn tick<P: Policy>(&mut self, x: V) -> V {
        let y = self.b0.mul_adde(x, self.s);
        self.s = flush::<V, P>(self.b1.mul_adde(x, -(self.a1 * y)));
        y
    }
}

/// Loop absorption for delays of `m` samples (per lane) so each band decays 60 dB in
/// `rt` seconds (low, mid, high, crossovers `xover` Hz): band gains `g_b = 10^(-3 m /
/// (fs T60_b))` as `g_mid` times a first-order low shelf (DC gain `g_lo / g_mid`) and
/// high shelf (Nyquist gain `g_hi / g_mid`), each with half its dB change at its
/// crossover. Exact at DC and Nyquist. Returns the (low, high) sections with zero state.
#[inline(always)]
pub(crate) fn absorption<V: TranscendentalMath>(
    m: V,
    fs: V,
    rt: [V::Element; 3],
    xover: [V::Element; 2],
) -> (Section<V>, Section<V>) {
    let three: V = const_splat!(int <V::Element>: 3);
    let per = -(three * V::LN_10) * m / fs;
    let g_lo = (per / V::splat(rt[0])).exp();
    let g_mid = (per / V::splat(rt[1])).exp();
    let g_hi = (per / V::splat(rt[2])).exp();
    shelves(fs, [g_lo, g_mid, g_hi], xover)
}

/// Gain `g_mid` times a first-order low shelf to DC gain `g_lo` and a high shelf to
/// Nyquist gain `g_hi` (linear gains `g`, per lane), each with half its dB change at
/// its crossover (`xover` Hz). Returns the (low, high) sections with zero state.
#[inline(always)]
pub(crate) fn shelves<V: TranscendentalMath>(fs: V, g: [V; 3], xover: [V::Element; 2]) -> (Section<V>, Section<V>) {
    let [g_lo, g_mid, g_hi] = g;
    let w_lo = (V::PI * V::splat(xover[0]) / fs).tan();
    let w_hi = (V::PI * V::splat(xover[1]) / fs).tan();
    // Low shelf (s + w sqrt G) / (s + w / sqrt G), times g_mid: DC gain g_lo.
    let r_lo = (g_lo / g_mid).sqrt();
    let mut lo = Section::bilinear(V::ONE, w_lo * r_lo, w_lo / r_lo);
    (lo.b0, lo.b1) = (lo.b0 * g_mid, lo.b1 * g_mid);
    // High shelf (G s + w sqrt G) / (s + w sqrt G): Nyquist gain G = g_hi / g_mid.
    let big = g_hi / g_mid;
    let r_hi = big.sqrt();
    (lo, Section::bilinear(big, w_hi * r_hi, w_hi * r_hi))
}

/// `len` samples at 44.1 kHz scaled to `sample_rate` Hz, rounded (Freeverb's lengths
/// are for 44.1 kHz, and scaling is common practice, not Jezar's).
pub const fn scale_44k1(len: usize, sample_rate: u32) -> usize {
    (len * sample_rate as usize + 22_050) / 44_100
}

/// A delay of `len` samples inside a shared buffer: a power-of-two ring of `rows` rows
/// of `LANES` elements from row `base`. The owner keeps one sample counter `t` for all
/// its rings. At tick `t` a ring writes row `t mod rows` and reads the row written
/// `len` ticks earlier, so no ring keeps its own position.
#[derive(Debug, Clone, Copy)]
struct Ring {
    base: usize,
    len: usize,
    rows: usize,
}

impl Ring {
    /// A ring of `len` samples (at least 1) starting at row `base`.
    #[inline(always)]
    fn new(base: usize, len: usize) -> Self {
        let len = len.max(1);
        Self {
            base,
            len,
            rows: len.next_power_of_two(),
        }
    }

    /// Element offset of the row for tick `t`.
    #[inline(always)]
    fn offset<V: GenericVector>(&self, t: usize) -> usize {
        (self.base + (t & (self.rows - 1))) * V::LANES
    }

    /// The sample written `len` ticks before tick `t`, without a bounds check.
    ///
    /// # Safety
    ///
    /// `buf` must hold at least `(base + rows) * LANES` elements.
    #[inline(always)]
    unsafe fn load<V: GenericVector>(&self, buf: &[V::Element], t: usize) -> V {
        unsafe { V::load_unaligned(buf.as_ptr().add(self.offset::<V>(t.wrapping_sub(self.len)))) }
    }

    /// Writes tick `t`'s sample, without a bounds check.
    ///
    /// # Safety
    ///
    /// As [`load`](Self::load).
    #[inline(always)]
    unsafe fn store<V: GenericVector>(&self, buf: &mut [V::Element], t: usize, v: V) {
        unsafe { v.store_unaligned(buf.as_mut_ptr().add(self.offset::<V>(t))) }
    }

    /// One stream with time in lanes (the 1-lane layout, one element per row): lane `j`
    /// is the sample written `len` ticks before tick `t + j`. With `len >= W::LANES`
    /// every lane was written before tick `t`.
    ///
    /// # Safety
    ///
    /// `buf` must hold at least `base + rows` elements.
    #[inline(always)]
    unsafe fn load_stream<W: GenericVector>(&self, buf: &[W::Element], t: usize) -> W {
        let s = t.wrapping_sub(self.len) & (self.rows - 1);
        unsafe { crate::stream::ring_load(buf.as_ptr().add(self.base), self.rows, s) }
    }

    /// Writes lanes `0..n` of `v` as ticks `t..t + n` (the 1-lane layout).
    ///
    /// # Safety
    ///
    /// As [`load_stream`](Self::load_stream), and `n <= W::LANES`.
    #[inline(always)]
    unsafe fn store_stream<W: GenericVector>(&self, buf: &mut [W::Element], t: usize, v: W, n: usize) {
        let s = t & (self.rows - 1);
        unsafe { crate::stream::ring_store(v, buf.as_mut_ptr().add(self.base), self.rows, s, n) }
    }
}

/// Householder reflection `$A = I - \frac{2}{N} \mathbf{1} \mathbf{1}^T$` applied to
/// `N` delay-line outputs in `O(N)`: `$y_i = x_i - \frac{2}{N} \sum_j x_j$`. Orthogonal
/// and its own inverse (`A^2 = I`), so an FDN with it as feedback matrix is lossless,
/// and every output mixes every input. J.-M. Jot and A. Chaigne, "Digital delay networks
/// for designing artificial reverberators" (AES 90th convention, 1991). Lanes are
/// independent networks.
#[inline(always)]
pub fn householder<V: FloatVector, const N: usize>(x: [V; N]) -> [V; N] {
    let mut sum = V::ZERO;
    thermite::__unroll_small!(const for i < N {
        sum += x[i];
    });
    let scale = -V::TWO / V::splat(<V::Element as FloatElement>::from_int(N as thermite::LargeInt));
    let s = sum * scale;
    let mut y = x;
    thermite::__unroll_small!(const for i < N {
        y[i] += s;
    });
    y
}

/// Comb feedback for a loop of `len` samples to decay 60 dB in `t60` seconds:
/// `g = 10^(-3 len / (sample_rate t60))`.
#[inline(always)]
pub fn loop_gain<V: TranscendentalMath>(len: usize, sample_rate: V, t60: V) -> V {
    let m = V::splat(<V::Element as FloatElement>::from_int(len as thermite::LargeInt));
    (-(m * const_splat!(int <V::Element>: 3)) / (sample_rate * t60) * V::LN_10).exp()
}

/// Smallest prime at or above `n` (`n >= 2`).
pub fn next_prime(n: usize) -> usize {
    let is_prime = |m: usize| m >= 2 && (2..).take_while(|d| d * d <= m).all(|d| !m.is_multiple_of(d));
    (n.max(2)..).find(|&m| is_prime(m)).expect("primes are unbounded")
}

/// Nearest prime to `n` (ties to the lower).
pub fn nearest_prime(n: usize) -> usize {
    let up = next_prime(n);
    let down = (2..=n).rev().find(|&m| next_prime(m) == m).unwrap_or(up);
    if n - down <= up - n { down } else { up }
}
