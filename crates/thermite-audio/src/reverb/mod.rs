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
mod fdn_layout;
#[cfg(feature = "alloc")]
pub mod fit;
pub mod freeverb;
pub mod geq;
pub mod hadamard;
mod hadamard_lines;
pub mod ir;
pub mod plate;
mod plate_lines;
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

#[thermite::no_panic_all]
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
#[thermite::no_panic]
pub(crate) fn absorption<V: TranscendentalMath>(
    m: V,
    fs: V,
    rt: [V::Element; 3],
    xover: [V::Element; 2],
) -> (Section<V>, Section<V>) {
    let three: V = const_splat!(int <V::Element>: 3);
    let per = -(three * V::LN_10) * m / fs;
    // Gains stop at e^-20 (-174 dB) so the ratios in `shelves` stay finite for any `rt`.
    let floor: V = const_splat!(int <V::Element>: -20);
    let g_lo = (per / V::splat(rt[0])).max(floor).exp();
    let g_mid = (per / V::splat(rt[1])).max(floor).exp();
    let g_hi = (per / V::splat(rt[2])).max(floor).exp();
    shelves(fs, [g_lo, g_mid, g_hi], xover)
}

/// Gain `g_mid` times a first-order low shelf to DC gain `g_lo` and a high shelf to
/// Nyquist gain `g_hi` (linear gains `g`, per lane), each with half its dB change at
/// its crossover (`xover` Hz, held to at most `0.49 fs`). Returns the (low, high) sections with zero state.
#[inline(always)]
#[thermite::no_panic]
pub(crate) fn shelves<V: TranscendentalMath>(fs: V, g: [V; 3], xover: [V::Element; 2]) -> (Section<V>, Section<V>) {
    let [g_lo, g_mid, g_hi] = g;
    // Past Nyquist the tangent is negative and the shelves are unstable.
    let top = fs * const_splat!(ratio <V::Element>: 49 / 100);
    let w_lo = (V::PI * V::splat(xover[0]).min(top) / fs).tan();
    let w_hi = (V::PI * V::splat(xover[1]).min(top) / fs).tan();
    // Low shelf (s + w sqrt G) / (s + w / sqrt G), times g_mid: DC gain g_lo.
    let r_lo = (g_lo / g_mid).sqrt();
    let mut lo = Section::bilinear(V::ONE, w_lo * r_lo, w_lo / r_lo);
    (lo.b0, lo.b1) = (lo.b0 * g_mid, lo.b1 * g_mid);
    // High shelf (G s + w sqrt G) / (s + w sqrt G): Nyquist gain G = g_hi / g_mid.
    let big = g_hi / g_mid;
    let r_hi = big.sqrt();
    (lo, Section::bilinear(big, w_hi * r_hi, w_hi * r_hi))
}

mod ring;

use ring::Ring;
pub use ring::scale_44k1;

#[thermite::no_panic_all]
impl Ring {
    /// The sample written `len` ticks before tick `t`, without a bounds check.
    ///
    /// # Safety
    ///
    /// `buf` must hold at least `(base + rows) * LANES` elements.
    #[inline(always)]
    unsafe fn load<V: GenericVector>(&self, buf: &[V::Element], t: usize) -> V {
        // SAFETY: `buf` holds `(base + rows) * LANES` elements, so that product did not
        // overflow and the row's elements are inside it (proved in `ring`).
        unsafe { V::load_unaligned(buf.as_ptr().add(self.offset_for(V::LANES, self.read_row_of(t)))) }
    }

    /// Writes tick `t`'s sample, without a bounds check.
    ///
    /// # Safety
    ///
    /// As [`load`](Self::load).
    #[inline(always)]
    unsafe fn store<V: GenericVector>(&self, buf: &mut [V::Element], t: usize, v: V) {
        // SAFETY: as in `load`.
        unsafe { v.store_unaligned(buf.as_mut_ptr().add(self.offset_for(V::LANES, self.row_of(t)))) }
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
        unsafe { crate::stream::ring_load(buf.as_ptr().add(self.base()), self.rows(), self.read_row_of(t)) }
    }

    /// Writes lanes `0..n` of `v` as ticks `t..t + n` (the 1-lane layout).
    ///
    /// # Safety
    ///
    /// As [`load_stream`](Self::load_stream), and `n <= W::LANES`.
    #[inline(always)]
    unsafe fn store_stream<W: GenericVector>(&self, buf: &mut [W::Element], t: usize, v: W, n: usize) {
        unsafe { crate::stream::ring_store(v, buf.as_mut_ptr().add(self.base()), self.rows(), self.row_of(t), n) }
    }
}

/// Householder reflection `$A = I - \frac{2}{N} \mathbf{1} \mathbf{1}^T$` applied to
/// `N` delay-line outputs in `O(N)`: `$y_i = x_i - \frac{2}{N} \sum_j x_j$`. Orthogonal
/// and its own inverse (`A^2 = I`), so an FDN with it as feedback matrix is lossless,
/// and every output mixes every input. J.-M. Jot and A. Chaigne, "Digital delay networks
/// for designing artificial reverberators" (AES 90th convention, 1991). Lanes are
/// independent networks.
#[inline(always)]
#[thermite::no_panic]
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
#[thermite::no_panic]
pub fn loop_gain<V: TranscendentalMath>(len: usize, sample_rate: V, t60: V) -> V {
    let m = V::splat(<V::Element as FloatElement>::from_int(len as thermite::LargeInt));
    (-(m * const_splat!(int <V::Element>: 3)) / (sample_rate * t60) * V::LN_10).exp()
}

/// Whether `m` is prime, by trial division.
fn is_prime(m: usize) -> bool {
    if m < 2 {
        return false;
    }
    let mut d = 2;
    // `d <= m / d` is `d * d <= m` without the overflow.
    while d <= m / d {
        if m % d == 0 {
            return false;
        }
        d += 1;
    }
    true
}

/// Smallest prime at or above `n` (2 for `n < 2`). `n` must not exceed the largest prime
/// a `usize` holds.
pub fn next_prime(n: usize) -> usize {
    let mut m = if n < 2 { 2 } else { n };
    while !is_prime(m) {
        m += 1;
    }
    m
}

/// Nearest prime to `n` (ties to the lower; 2 for `n < 2`).
#[thermite::no_panic]
pub fn nearest_prime(n: usize) -> usize {
    if n < 2 {
        return 2;
    }
    let up = next_prime(n);
    let mut down = n;
    // Ends at 2 at the latest.
    while !is_prime(down) {
        down -= 1;
    }
    if n - down <= up - n { down } else { up }
}
